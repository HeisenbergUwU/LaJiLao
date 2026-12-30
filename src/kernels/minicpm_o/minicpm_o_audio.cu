// MiniCPM-o 5.5 audio encoder kernels (Whisper-medium encoder + projector) for
// sm_75 (Turing). FP32 accumulation throughout, FP16 tensor-core GEMMs via
// cuBLAS with FP32 compute, explicit device placement, streaming FP32 KV cache.
#include "lajilao/kernels/minicpm_o/minicpm_o_audio_kernels.hpp"

#include "lajilao/core/device.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o::audio_kernels
{
    namespace
    {
        void cublas_check(cublasStatus_t st, const char *what)
        {
            if (st == CUBLAS_STATUS_SUCCESS)
                return;
            std::ostringstream msg;
            msg << "MiniCPM-o audio cuBLAS error in " << what << ": status " << static_cast<int>(st);
            throw std::runtime_error(msg.str());
        }

        void set_current_device(int device) { Device(device).set_current(); }

        void ensure_buffer(DeviceBuffer &buf, int device, size_t bytes)
        {
            if (buf.bytes() < bytes)
                buf = DeviceBuffer(device, bytes);
        }

        __device__ __forceinline__ float warp_sum(float v)
        {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            return v;
        }

        __device__ __forceinline__ float warp_max(float v)
        {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            return v;
        }

        __device__ __forceinline__ float exact_gelu(float x)
        {
            return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        }

        // ------------------------------------------------------------------
        // Whisper conv1/conv2 + exact GELU
        // Weight layout matches PyTorch Conv1d: [out_c, in_c, 3] F16.
        // CHANNEL_MAJOR_INPUT: input is [in_c, T_in] (mel); otherwise [T_in, in_c].
        // Output is always token-major [T_out, out_c].
        // ------------------------------------------------------------------
        template <bool CHANNEL_MAJOR_INPUT>
        __global__ void conv1d_gelu_kernel(const __half *__restrict__ w,
                                           const float *__restrict__ bias,
                                           const float *__restrict__ x, float *__restrict__ y,
                                           int T_in, int in_c, int out_c, int T_out, int stride,
                                           int pad)
        {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int total = T_out * out_c;
            if (idx >= total)
                return;
            const int t = idx / out_c;
            const int o = idx - t * out_c;
            float acc = bias[o];
            const int base_t = t * stride - pad;
            for (int i = 0; i < in_c; ++i)
            {
                const __half *wp =
                    w + (static_cast<size_t>(o) * in_c + static_cast<size_t>(i)) * 3u;
                float w0 = __half2float(wp[0]);
                float w1 = __half2float(wp[1]);
                float w2 = __half2float(wp[2]);
                const int t0 = base_t;
                if (t0 >= 0 && t0 < T_in)
                {
                    const float xv = CHANNEL_MAJOR_INPUT
                                         ? x[static_cast<size_t>(i) * T_in + t0]
                                         : x[static_cast<size_t>(t0) * in_c + i];
                    acc += w0 * xv;
                }
                const int t1 = base_t + 1;
                if (t1 >= 0 && t1 < T_in)
                {
                    const float xv = CHANNEL_MAJOR_INPUT
                                         ? x[static_cast<size_t>(i) * T_in + t1]
                                         : x[static_cast<size_t>(t1) * in_c + i];
                    acc += w1 * xv;
                }
                const int t2 = base_t + 2;
                if (t2 >= 0 && t2 < T_in)
                {
                    const float xv = CHANNEL_MAJOR_INPUT
                                         ? x[static_cast<size_t>(i) * T_in + t2]
                                         : x[static_cast<size_t>(t2) * in_c + i];
                    acc += w2 * xv;
                }
            }
            y[static_cast<size_t>(t) * out_c + o] = exact_gelu(acc);
        }

        // ------------------------------------------------------------------
        // Positional embedding add, in place. Matches MiniCPMWhisperEncoder:
        // repeat the last positional row if the sequence exceeds max positions.
        // ------------------------------------------------------------------
        __global__ void add_positions_kernel(float *__restrict__ x,
                                             const float *__restrict__ pos_emb, int T, int offset,
                                             int max_positions, int dim)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(T) * dim;
            if (idx >= total)
                return;
            const int t = static_cast<int>(idx / dim);
            const int d = static_cast<int>(idx % dim);
            int p = offset + t;
            if (p >= max_positions)
                p = max_positions - 1;
            x[idx] += pos_emb[static_cast<size_t>(p) * dim + d];
        }

        // ------------------------------------------------------------------
        // LayerNorm (hidden = 1024 exactly, blockDim = 256, 4 elements/thread)
        // ------------------------------------------------------------------
        __global__ void layernorm1024_kernel(const float *__restrict__ x,
                                             const float *__restrict__ w,
                                             const float *__restrict__ b, float *__restrict__ y,
                                             int T, float eps)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const float *xp = x + static_cast<size_t>(t) * 1024;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = xp[tid + i * 256];
            float sum = v[0] + v[1] + v[2] + v[3];
            float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            sum = warp_sum(sum);
            sq = warp_sum(sq);
            __shared__ float s_sum[8];
            __shared__ float s_sq[8];
            __shared__ float s_mean;
            __shared__ float s_inv;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (lane == 0)
            {
                s_sum[warp] = sum;
                s_sq[warp] = sq;
            }
            __syncthreads();
            if (tid == 0)
            {
                float tot = 0.0f;
                float totsq = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    tot += s_sum[i];
                    totsq += s_sq[i];
                }
                const float mean = tot * (1.0f / 1024.0f);
                float var = totsq * (1.0f / 1024.0f) - mean * mean;
                if (var < 0.0f)
                    var = 0.0f;
                s_mean = mean;
                s_inv = 1.0f / sqrtf(var + eps);
            }
            __syncthreads();
            float *yp = y + static_cast<size_t>(t) * 1024;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int d = tid + i * 256;
                yp[d] = (v[i] - s_mean) * s_inv * w[d] + b[d];
            }
        }

        __global__ void bias_add_kernel(float *__restrict__ y, const float *__restrict__ b,
                                        size_t total, int cols)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            y[idx] += b[idx % static_cast<size_t>(cols)];
        }

        __global__ void residual_add_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                            size_t total)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            dst[idx] += src[idx];
        }

        __global__ void gelu_inplace_kernel(float *__restrict__ x, size_t total)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            x[idx] = exact_gelu(x[idx]);
        }

        __global__ void relu_inplace_kernel(float *__restrict__ x, size_t total)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            x[idx] = x[idx] > 0.0f ? x[idx] : 0.0f;
        }

        __global__ void fp32_to_fp16_kernel(const float *__restrict__ x, __half *__restrict__ y,
                                            size_t total)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            y[idx] = __float2half_rn(x[idx]);
        }

        // ------------------------------------------------------------------
        // Store current K/V into layer cache [capacity, 1024]
        // ------------------------------------------------------------------
        __global__ void store_kv_kernel(const float *__restrict__ k,
                                        const float *__restrict__ v, float *__restrict__ k_cache,
                                        float *__restrict__ v_cache, int T, int past, int dim)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(T) * dim;
            if (idx >= total)
                return;
            const int t = static_cast<int>(idx / dim);
            const int d = static_cast<int>(idx % dim);
            const size_t src = idx;
            const size_t dst = static_cast<size_t>(past + t) * dim + d;
            k_cache[dst] = k[src];
            v_cache[dst] = v[src];
        }

        // ------------------------------------------------------------------
        // Whisper encoder self-attention (full bidirectional over cache).
        // One warp per (query token, head); head_dim = 64 (2 values/lane).
        // Grid: (T, 16), block: 32. Dynamic shared: total_seq floats.
        // ------------------------------------------------------------------
        __global__ void whisper_attention_kernel(const float *__restrict__ q,
                                                 const float *__restrict__ k_cache,
                                                 const float *__restrict__ v_cache,
                                                 float *__restrict__ out, int T, int past,
                                                 int heads, int head_dim)
        {
            extern __shared__ float scores[];
            const int t = static_cast<int>(blockIdx.x);
            const int h = static_cast<int>(blockIdx.y);
            const int lane = static_cast<int>(threadIdx.x);
            const int total = past + T;
            const int stride = heads * head_dim;
            const float *qp = q + static_cast<size_t>(t) * stride + h * head_dim;
            const float q0 = qp[lane];
            const float q1 = qp[lane + 32];
            const float scale = rsqrtf(static_cast<float>(head_dim));
            for (int s = 0; s < total; ++s)
            {
                const float *kp = k_cache + static_cast<size_t>(s) * stride + h * head_dim;
                float dot = q0 * kp[lane] + q1 * kp[lane + 32];
                dot = warp_sum(dot);
                if (lane == 0)
                    scores[s] = dot * scale;
            }
            __syncwarp();
            float lmax = -3.402823466e+38F;
            for (int s = lane; s < total; s += 32)
                lmax = fmaxf(lmax, scores[s]);
            lmax = warp_max(lmax);
            lmax = __shfl_sync(0xffffffffu, lmax, 0);
            float lsum = 0.0f;
            for (int s = lane; s < total; s += 32)
            {
                const float e = expf(scores[s] - lmax);
                scores[s] = e;
                lsum += e;
            }
            lsum = warp_sum(lsum);
            lsum = __shfl_sync(0xffffffffu, lsum, 0);
            const float inv_sum = 1.0f / lsum;
            float o0 = 0.0f;
            float o1 = 0.0f;
            for (int s = 0; s < total; ++s)
            {
                const float p = scores[s] * inv_sum;
                const float *vp = v_cache + static_cast<size_t>(s) * stride + h * head_dim;
                o0 += p * vp[lane];
                o1 += p * vp[lane + 32];
            }
            float *op = out + static_cast<size_t>(t) * stride + h * head_dim;
            op[lane] = o0;
            op[lane + 32] = o1;
        }

        __global__ void avg_pool5_kernel(const float *__restrict__ in, float *__restrict__ out,
                                         int n_out, int dim)
        {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(n_out) * dim;
            if (idx >= total)
                return;
            const int tok = static_cast<int>(idx / dim);
            const int d = static_cast<int>(idx % dim);
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 5; ++i)
                sum += in[static_cast<size_t>(tok * 5 + i) * dim + d];
            out[idx] = sum * 0.2f;
        }

    } // namespace

    struct AudioGpuContext
    {
        int device = 0;
        int max_positions = kMaxPositions;
        int kv_capacity = 0;
        int past_len = 0;
        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;

        std::vector<AudioLayerWeights> layers;
        AudioWeights weights;

        DeviceBuffer kv_k;
        DeviceBuffer kv_v;

        // Workspace buffers (grown on demand).
        DeviceBuffer d_mel;
        DeviceBuffer d_conv1;
        DeviceBuffer d_hidden;
        DeviceBuffer d_norm;
        DeviceBuffer d_q;
        DeviceBuffer d_k;
        DeviceBuffer d_v;
        DeviceBuffer d_attn;
        DeviceBuffer d_proj;
        DeviceBuffer d_fc;
        DeviceBuffer d_proj2;
        DeviceBuffer d_half;
        DeviceBuffer d_pooled;
    };

    namespace
    {
        void ensure_kv(AudioGpuContext *c, int needed)
        {
            if (needed <= c->kv_capacity)
                return;
            if (needed > c->max_positions)
                throw std::runtime_error("MiniCPM-o audio: sequence length " +
                                         std::to_string(needed) + " exceeds max_positions " +
                                         std::to_string(c->max_positions));
            const int new_cap =
                std::min(c->max_positions, std::max(needed, std::max(64, c->kv_capacity * 2)));
            const int n_layers = static_cast<int>(c->layers.size());
            const size_t layer_bytes =
                static_cast<size_t>(new_cap) * kHidden * sizeof(float);
            DeviceBuffer nk(c->device, static_cast<size_t>(n_layers) * layer_bytes);
            DeviceBuffer nv(c->device, static_cast<size_t>(n_layers) * layer_bytes);
            if (c->kv_capacity > 0 && c->past_len > 0)
            {
                const size_t used_bytes =
                    static_cast<size_t>(c->past_len) * kHidden * sizeof(float);
                const size_t old_layer_bytes =
                    static_cast<size_t>(c->kv_capacity) * kHidden * sizeof(float);
                for (int l = 0; l < n_layers; ++l)
                {
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<char *>(nk.data()) + static_cast<size_t>(l) * layer_bytes,
                        static_cast<const char *>(c->kv_k.data()) +
                            static_cast<size_t>(l) * old_layer_bytes,
                        used_bytes, cudaMemcpyDeviceToDevice, c->stream));
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<char *>(nv.data()) + static_cast<size_t>(l) * layer_bytes,
                        static_cast<const char *>(c->kv_v.data()) +
                            static_cast<size_t>(l) * old_layer_bytes,
                        used_bytes, cudaMemcpyDeviceToDevice, c->stream));
                }
                LAJILAO_CUDA_CHECK(cudaStreamSynchronize(c->stream));
            }
            c->kv_k = std::move(nk);
            c->kv_v = std::move(nv);
            c->kv_capacity = new_cap;
        }

        void gemm_fp16(AudioGpuContext *c, const void *w_f16, const float *bias,
                       const float *x_f32, float *y_f32, int T, int in_dim, int out_dim)
        {
            const size_t n_x = static_cast<size_t>(T) * in_dim;
            __half *x_half = c->d_half.as<__half>();
            const int threads = 256;
            const int blocks = static_cast<int>((n_x + threads - 1) / threads);
            fp32_to_fp16_kernel<<<blocks, threads, 0, c->stream>>>(x_f32, x_half, n_x);

            const float alpha = 1.0f;
            const float beta = 0.0f;
            // Row-major X[T,in] * W[out,in]^T -> Y[T,out].
            // Viewed column-major: Y_c[out,T] = W_c^T[out,in] * X_c[in,T].
            cublas_check(
                cublasGemmEx(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_dim, T, in_dim, &alpha,
                             w_f16, CUDA_R_16F, in_dim, x_half, CUDA_R_16F, in_dim, &beta, y_f32,
                             CUDA_R_32F, out_dim, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "cublasGemmEx");
            if (bias)
            {
                const size_t n_y = static_cast<size_t>(T) * out_dim;
                const int bblocks = static_cast<int>((n_y + threads - 1) / threads);
                bias_add_kernel<<<bblocks, threads, 0, c->stream>>>(y_f32, bias, n_y, out_dim);
            }
        }
    } // namespace

    AudioGpuContext *audio_gpu_create(int device, int max_positions, const AudioWeights &weights)
    {
        if (weights.num_layers <= 0 || !weights.layers)
            throw std::runtime_error("MiniCPM-o audio: invalid weight table");
        AudioGpuContext *c = new AudioGpuContext();
        c->device = device;
        c->max_positions = max_positions > 0 ? max_positions : kMaxPositions;
        c->layers.assign(weights.layers, weights.layers + weights.num_layers);
        c->weights = weights;
        c->weights.layers = c->layers.data();
        try
        {
            set_current_device(device);
            LAJILAO_CUDA_CHECK(
                cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
            cublas_check(cublasCreate(&c->cublas), "cublasCreate");
            cublas_check(cublasSetStream(c->cublas, c->stream), "cublasSetStream");
        }
        catch (...)
        {
            audio_gpu_destroy(c);
            throw;
        }
        return c;
    }

    void audio_gpu_destroy(AudioGpuContext *ctx)
    {
        if (!ctx)
            return;
        (void)cudaSetDevice(ctx->device);
        if (ctx->stream)
            (void)cudaStreamSynchronize(ctx->stream);
        if (ctx->cublas)
            (void)cublasDestroy(ctx->cublas);
        if (ctx->stream)
            (void)cudaStreamDestroy(ctx->stream);
        delete ctx;
    }

    void audio_gpu_reset(AudioGpuContext *ctx)
    {
        if (ctx)
            ctx->past_len = 0;
    }

    int audio_gpu_position(const AudioGpuContext *ctx) { return ctx ? ctx->past_len : 0; }

    int audio_gpu_forward(AudioGpuContext *ctx, const float *mel_host, int T_mel,
                          float *out_host, int out_capacity_tokens)
    {
        if (!ctx || !mel_host || T_mel <= 0 || !out_host)
            return -1;
        if (T_mel > 2 * ctx->max_positions)
            throw std::runtime_error("MiniCPM-o audio: mel length " + std::to_string(T_mel) +
                                     " exceeds 2*max_positions");
        const int T_conv = (T_mel + 1) / 2;
        if (T_conv > ctx->max_positions)
            throw std::runtime_error("MiniCPM-o audio: conv sequence " +
                                     std::to_string(T_conv) + " exceeds max_positions " +
                                     std::to_string(ctx->max_positions));
        if (T_conv < kPoolStep)
            return 0;
        const int n_out = T_conv / kPoolStep;
        if (n_out > out_capacity_tokens)
            return -1;

        // Mirror MiniCPMWhisperEncoder streaming cache management: reset the
        // cache once past + current would reach the positional table length.
        if (ctx->past_len + T_conv >= ctx->max_positions)
            ctx->past_len = 0;
        const int past = ctx->past_len;
        const int total = past + T_conv;
        ensure_kv(ctx, total);

        set_current_device(ctx->device);

        const int n_layers = static_cast<int>(ctx->layers.size());
        ensure_buffer(ctx->d_mel, ctx->device,
                      static_cast<size_t>(kMels) * T_mel * sizeof(float));
        ensure_buffer(ctx->d_conv1, ctx->device,
                      static_cast<size_t>(T_mel) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_hidden, ctx->device,
                      static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_norm, ctx->device,
                      static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_q, ctx->device, static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_k, ctx->device, static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_v, ctx->device, static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_attn, ctx->device,
                      static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_proj, ctx->device,
                      static_cast<size_t>(T_conv) * kHidden * sizeof(float));
        ensure_buffer(ctx->d_fc, ctx->device, static_cast<size_t>(T_conv) * kFfn * sizeof(float));
        ensure_buffer(ctx->d_proj2, ctx->device,
                      static_cast<size_t>(T_conv) * kOutDim * sizeof(float));
        ensure_buffer(ctx->d_half, ctx->device,
                      static_cast<size_t>(T_conv) * kFfn * sizeof(__half));
        ensure_buffer(ctx->d_pooled, ctx->device,
                      static_cast<size_t>(n_out) * kOutDim * sizeof(float));

        LAJILAO_CUDA_CHECK(cudaMemcpyAsync(ctx->d_mel.data(), mel_host,
                                           static_cast<size_t>(kMels) * T_mel * sizeof(float),
                                           cudaMemcpyHostToDevice, ctx->stream));

        const AudioWeights &w = ctx->weights;
        const int threads = 256;
        // conv1: mel [80, T_mel] -> [T_mel, 1024]
        {
            const int total_o = T_mel * kHidden;
            const int blocks = (total_o + threads - 1) / threads;
            conv1d_gelu_kernel<true><<<blocks, threads, 0, ctx->stream>>>(
                static_cast<const __half *>(w.conv1_w), w.conv1_b,
                ctx->d_mel.as<float>(), ctx->d_conv1.as<float>(), T_mel, kMels, kHidden, T_mel,
                1, 1);
        }
        // conv2: [T_mel, 1024] -> [T_conv, 1024]
        {
            const int total_o = T_conv * kHidden;
            const int blocks = (total_o + threads - 1) / threads;
            conv1d_gelu_kernel<false><<<blocks, threads, 0, ctx->stream>>>(
                static_cast<const __half *>(w.conv2_w), w.conv2_b,
                ctx->d_conv1.as<float>(), ctx->d_hidden.as<float>(), T_mel, kHidden, kHidden,
                T_conv, 2, 1);
        }
        // positional embedding
        {
            const size_t total_o = static_cast<size_t>(T_conv) * kHidden;
            const int blocks = static_cast<int>((total_o + threads - 1) / threads);
            add_positions_kernel<<<blocks, threads, 0, ctx->stream>>>(
                ctx->d_hidden.as<float>(), w.pos_emb, T_conv, past, ctx->max_positions, kHidden);
        }

        const size_t hidden_elems = static_cast<size_t>(T_conv) * kHidden;
        for (int l = 0; l < n_layers; ++l)
        {
            const AudioLayerWeights &lw = ctx->layers[l];
            // pre-attention LayerNorm
            layernorm1024_kernel<<<T_conv, 256, 0, ctx->stream>>>(
                ctx->d_hidden.as<float>(), lw.attn_ln_w, lw.attn_ln_b,
                ctx->d_norm.as<float>(), T_conv, kLayerNormEps);
            gemm_fp16(ctx, lw.q_w, lw.q_b, ctx->d_norm.as<float>(), ctx->d_q.as<float>(), T_conv,
                      kHidden, kHidden);
            gemm_fp16(ctx, lw.k_w, nullptr, ctx->d_norm.as<float>(), ctx->d_k.as<float>(), T_conv,
                      kHidden, kHidden);
            gemm_fp16(ctx, lw.v_w, lw.v_b, ctx->d_norm.as<float>(), ctx->d_v.as<float>(), T_conv,
                      kHidden, kHidden);

            float *k_layer = ctx->kv_k.as<float>() +
                             static_cast<size_t>(l) * ctx->kv_capacity * kHidden;
            float *v_layer = ctx->kv_v.as<float>() +
                             static_cast<size_t>(l) * ctx->kv_capacity * kHidden;
            {
                const size_t total_o = hidden_elems;
                const int blocks = static_cast<int>((total_o + threads - 1) / threads);
                store_kv_kernel<<<blocks, threads, 0, ctx->stream>>>(
                    ctx->d_k.as<float>(), ctx->d_v.as<float>(), k_layer, v_layer, T_conv, past,
                    kHidden);
            }
            {
                const size_t shared = static_cast<size_t>(total) * sizeof(float);
                dim3 grid(T_conv, kHeads);
                whisper_attention_kernel<<<grid, 32, shared, ctx->stream>>>(
                    ctx->d_q.as<float>(), k_layer, v_layer, ctx->d_attn.as<float>(), T_conv, past,
                    kHeads, kHeadDim);
            }
            gemm_fp16(ctx, lw.out_w, lw.out_b, ctx->d_attn.as<float>(), ctx->d_proj.as<float>(),
                      T_conv, kHidden, kHidden);
            {
                const int blocks = static_cast<int>((hidden_elems + threads - 1) / threads);
                residual_add_kernel<<<blocks, threads, 0, ctx->stream>>>(
                    ctx->d_hidden.as<float>(), ctx->d_proj.as<float>(), hidden_elems);
            }

            // MLP
            layernorm1024_kernel<<<T_conv, 256, 0, ctx->stream>>>(
                ctx->d_hidden.as<float>(), lw.mlp_ln_w, lw.mlp_ln_b,
                ctx->d_norm.as<float>(), T_conv, kLayerNormEps);
            gemm_fp16(ctx, lw.fc1_w, lw.fc1_b, ctx->d_norm.as<float>(), ctx->d_fc.as<float>(),
                      T_conv, kHidden, kFfn);
            {
                const size_t elems = static_cast<size_t>(T_conv) * kFfn;
                const int blocks = static_cast<int>((elems + threads - 1) / threads);
                gelu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(ctx->d_fc.as<float>(),
                                                                         elems);
            }
            gemm_fp16(ctx, lw.fc2_w, lw.fc2_b, ctx->d_fc.as<float>(), ctx->d_proj.as<float>(),
                      T_conv, kFfn, kHidden);
            {
                const int blocks = static_cast<int>((hidden_elems + threads - 1) / threads);
                residual_add_kernel<<<blocks, threads, 0, ctx->stream>>>(
                    ctx->d_hidden.as<float>(), ctx->d_proj.as<float>(), hidden_elems);
            }
        }

        // final LayerNorm
        layernorm1024_kernel<<<T_conv, 256, 0, ctx->stream>>>(
            ctx->d_hidden.as<float>(), w.ln_post_w, w.ln_post_b, ctx->d_norm.as<float>(), T_conv,
            kLayerNormEps);

        // projector: linear1 (1024 -> 2048) + ReLU + linear2 (2048 -> 2048)
        gemm_fp16(ctx, w.proj1_w, w.proj1_b, ctx->d_norm.as<float>(), ctx->d_fc.as<float>(),
                  T_conv, kHidden, kOutDim);
        {
            const size_t elems = static_cast<size_t>(T_conv) * kOutDim;
            const int blocks = static_cast<int>((elems + threads - 1) / threads);
            relu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(ctx->d_fc.as<float>(), elems);
        }
        gemm_fp16(ctx, w.proj2_w, w.proj2_b, ctx->d_fc.as<float>(), ctx->d_proj2.as<float>(),
                  T_conv, kOutDim, kOutDim);
        {
            const size_t elems = static_cast<size_t>(n_out) * kOutDim;
            const int blocks = static_cast<int>((elems + threads - 1) / threads);
            avg_pool5_kernel<<<blocks, threads, 0, ctx->stream>>>(ctx->d_proj2.as<float>(),
                                                                   ctx->d_pooled.as<float>(), n_out,
                                                                   kOutDim);
        }

        LAJILAO_CUDA_CHECK(cudaGetLastError());
        const size_t out_bytes = static_cast<size_t>(n_out) * kOutDim * sizeof(float);
        LAJILAO_CUDA_CHECK(
            cudaMemcpyAsync(out_host, ctx->d_pooled.data(), out_bytes, cudaMemcpyDeviceToHost,
                            ctx->stream));
        LAJILAO_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        ctx->past_len = total;
        return n_out;
    }
} // namespace lajilao::models::minicpm_o::audio_kernels
