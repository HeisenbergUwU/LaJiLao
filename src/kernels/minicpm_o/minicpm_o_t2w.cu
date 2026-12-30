// MiniCPM-o 5.5 Token2Wav (O5) CUDA primitives (sm_75, FP32 only).
#include "lajilao/kernels/minicpm_o/minicpm_o_t2w.hpp"
#include "lajilao/core/device.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o::t2w
{
    namespace
    {
        void check_cuda(cudaError_t err, const char *what)
        {
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("Token2Wav CUDA error in ") + what + ": " +
                                         cudaGetErrorString(err));
        }

        void check_cublas(cublasStatus_t st, const char *what)
        {
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error(std::string("Token2Wav cuBLAS error in ") + what + ": " +
                                         std::to_string(static_cast<int>(st)));
        }
    } // namespace

    class GpuCore
    {
    public:
        int device = 0;
        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;
        std::map<size_t, std::vector<void *>> free_blocks;
        std::vector<void *> all_blocks;
    };

    GpuCore *gpu_create(int device)
    {
        LAJILAO_CUDA_CHECK(cudaSetDevice(device));
        auto *core = new GpuCore();
        core->device = device;
        check_cuda(cudaStreamCreateWithFlags(&core->stream, cudaStreamNonBlocking), "stream create");
        check_cublas(cublasCreate(&core->cublas), "cublas create");
        check_cublas(cublasSetStream(core->cublas, core->stream), "cublas set stream");
#if defined(CUBLAS_PEDANTIC_MATH)
        check_cublas(cublasSetMathMode(core->cublas, CUBLAS_PEDANTIC_MATH), "cublas math mode");
#endif
        return core;
    }

    void gpu_destroy(GpuCore *core)
    {
        if (!core)
            return;
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        if (core->stream)
            (void)cudaStreamSynchronize(core->stream);
        if (core->cublas)
            cublasDestroy(core->cublas);
        for (void *p : core->all_blocks)
            (void)cudaFree(p);
        if (core->stream)
            (void)cudaStreamDestroy(core->stream);
        delete core;
    }

    void gpu_sync(GpuCore *core)
    {
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        check_cuda(cudaStreamSynchronize(core->stream), "stream sync");
    }

    int gpu_device(const GpuCore *core) { return core->device; }

    void *gpu_alloc(GpuCore *core, size_t bytes)
    {
        if (bytes == 0)
            bytes = 4;
        auto it = core->free_blocks.find(bytes);
        if (it != core->free_blocks.end() && !it->second.empty())
        {
            void *p = it->second.back();
            it->second.pop_back();
            return p;
        }
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        void *p = nullptr;
        check_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
        core->all_blocks.push_back(p);
        return p;
    }

    void gpu_free(GpuCore *core, void *ptr, size_t bytes)
    {
        if (!ptr)
            return;
        if (bytes == 0)
            bytes = 4;
        core->free_blocks[bytes].push_back(ptr);
    }

    void gpu_upload(GpuCore *core, void *dst, const void *src, size_t bytes)
    {
        if (bytes == 0)
            return;
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, core->stream), "H2D");
        check_cuda(cudaStreamSynchronize(core->stream), "H2D sync");
    }

    void gpu_download(GpuCore *core, void *dst, const void *src, size_t bytes)
    {
        if (bytes == 0)
            return;
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, core->stream), "D2H");
        check_cuda(cudaStreamSynchronize(core->stream), "D2H sync");
    }

    void gpu_copy(GpuCore *core, void *dst, const void *src, size_t bytes)
    {
        if (bytes == 0)
            return;
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, core->stream), "D2D");
    }

    void gpu_zero(GpuCore *core, void *dst, size_t bytes)
    {
        if (bytes == 0)
            return;
        LAJILAO_CUDA_CHECK(cudaSetDevice(core->device));
        check_cuda(cudaMemsetAsync(dst, 0, bytes, core->stream), "memset");
    }

    namespace
    {
        __global__ void gather_kernel(float *__restrict__ dst, const float *__restrict__ table,
                                      const int32_t *__restrict__ ids, int n, int C)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = n * C;
            if (idx >= total)
                return;
            const int t = idx / C;
            const int c = idx - t * C;
            const int id = ids[t];
            dst[idx] = table[static_cast<size_t>(id) * C + c];
        }

        __global__ void add_bias_kernel(float *__restrict__ y, const float *__restrict__ b,
                                        int rows, int cols)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = rows * cols;
            if (idx >= total)
                return;
            y[idx] += b[idx % cols];
        }

        __global__ void add_inplace_kernel(float *__restrict__ a, const float *__restrict__ b, size_t n)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < n)
                a[idx] += b[idx];
        }

        __global__ void add_scaled_rowvec_kernel(float *__restrict__ x, const float *__restrict__ d,
                                                 const float *__restrict__ g, int rows, int cols)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = rows * cols;
            if (idx >= total)
                return;
            const int c = idx % cols;
            x[idx] += d[idx] * g[c];
        }

        __global__ void scale_kernel(float *__restrict__ x, float s, size_t n)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < n)
                x[idx] *= s;
        }

        __global__ void modulate_kernel(float *__restrict__ y, const float *__restrict__ x,
                                        const float *__restrict__ shift, const float *__restrict__ scale,
                                        int rows, int cols)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = rows * cols;
            if (idx >= total)
                return;
            const int c = idx % cols;
            const float v = x[idx];
            float cur = v + v * scale[c];
            cur += shift[c];
            y[idx] = cur;
        }

        __global__ void layernorm_kernel(float *__restrict__ y, const float *__restrict__ x,
                                         const float *__restrict__ w, const float *__restrict__ b,
                                         int rows, int cols, float eps)
        {
            const int row = blockIdx.x;
            const int tid = threadIdx.x;
            const float *src = x + static_cast<size_t>(row) * cols;
            float *dst = y + static_cast<size_t>(row) * cols;
            __shared__ float sdata[32];
            float sum = 0.0f;
            for (int i = tid; i < cols; i += blockDim.x)
                sum += src[i];
            // warp + block reduce
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if ((tid & 31) == 0)
                sdata[tid >> 5] = sum;
            __syncthreads();
            if (tid < 32)
            {
                float v = (tid < (blockDim.x + 31) / 32) ? sdata[tid] : 0.0f;
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (tid == 0)
                    sdata[0] = v;
            }
            __syncthreads();
            const float mean = sdata[0] / static_cast<float>(cols);
            float var = 0.0f;
            for (int i = tid; i < cols; i += blockDim.x)
            {
                const float d = src[i] - mean;
                var += d * d;
            }
            for (int off = 16; off > 0; off >>= 1)
                var += __shfl_xor_sync(0xffffffffu, var, off);
            if ((tid & 31) == 0)
                sdata[tid >> 5] = var;
            __syncthreads();
            if (tid < 32)
            {
                float v = (tid < (blockDim.x + 31) / 32) ? sdata[tid] : 0.0f;
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (tid == 0)
                    sdata[0] = v;
            }
            __syncthreads();
            const float inv = rsqrtf(sdata[0] / static_cast<float>(cols) + eps);
            for (int i = tid; i < cols; i += blockDim.x)
            {
                float v = (src[i] - mean) * inv;
                if (w)
                    v *= w[i];
                if (b)
                    v += b[i];
                dst[i] = v;
            }
        }

        __global__ void l2norm_kernel(float *__restrict__ y, const float *__restrict__ x, int n, float eps)
        {
            __shared__ float sdata[32];
            float sum = 0.0f;
            for (int i = threadIdx.x; i < n; i += blockDim.x)
                sum += x[i] * x[i];
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if ((threadIdx.x & 31) == 0)
                sdata[threadIdx.x >> 5] = sum;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float v = (threadIdx.x < (blockDim.x + 31) / 32) ? sdata[threadIdx.x] : 0.0f;
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (threadIdx.x == 0)
                    sdata[0] = v;
            }
            __syncthreads();
            const float inv = 1.0f / sqrtf(sdata[0] + eps);
            for (int i = threadIdx.x; i < n; i += blockDim.x)
                y[i] = x[i] * inv;
        }

        template <int OP>
        __global__ void unary_kernel(float *__restrict__ y, const float *__restrict__ x, size_t n, float param)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n)
                return;
            const float v = x[idx];
            float o = v;
            if (OP == 0) // gelu (tanh approximation, ggml)
            {
                const float k = 0.7978845608028654f;
                o = 0.5f * v * (1.0f + tanhf(k * v * (1.0f + 0.044715f * v * v)));
            }
            else if (OP == 1) // silu
                o = v / (1.0f + expf(-v));
            else if (OP == 2) // elu
                o = (v > 0.0f) ? v : expm1f(v);
            else if (OP == 3) // leaky relu
                o = (v > 0.0f) ? v : 0.0f;
            if (OP == 3)
                o += param * ((v < 0.0f) ? v : 0.0f);
            else if (OP == 4) // mish
            {
                const float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
                o = v * tanhf(sp);
            }
            else if (OP == 5) // tanh
                o = tanhf(v);
            y[idx] = o;
        }

        __global__ void snake_kernel(float *__restrict__ y, const float *__restrict__ x,
                                     const float *__restrict__ alpha, int rows, int cols)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = rows * cols;
            if (idx >= total)
                return;
            const int c = idx % cols;
            const float a = alpha[c];
            const float p = sinf(x[idx] * a);
            y[idx] = x[idx] + (p * p) / (a + 1e-9f);
        }

        __global__ void attn_plain_scores_kernel(float *__restrict__ scores,
                                                 const float *__restrict__ q,
                                                 const float *__restrict__ k,
                                                 int B, int Tq, int Tk, int H, int D)
        {
            const int block = blockIdx.x; // (b*H + h)*Tq + qid
            const int qid = block % Tq;
            const int bh = block / Tq;
            const int h = bh % H;
            const int b = bh / H;
            const float scale = rsqrtf(static_cast<float>(D));
            const float *qp = q + (static_cast<size_t>(b) * Tq + qid) * (H * D) + h * D;
            for (int kid = threadIdx.x; kid < Tk; kid += blockDim.x)
            {
                const float *kp = k + (static_cast<size_t>(b) * Tk + kid) * (H * D) + h * D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d)
                    acc += qp[d] * kp[d];
                scores[(static_cast<size_t>(bh) * Tq + qid) * Tk + kid] = acc * scale;
            }
        }

        __global__ void attn_relpos_scores_kernel(float *__restrict__ scores,
                                                  const float *__restrict__ q,
                                                  const float *__restrict__ k,
                                                  const float *__restrict__ p,
                                                  const float *__restrict__ u,
                                                  const float *__restrict__ v,
                                                  int Tq, int Tk, int H, int D)
        {
            const int block = blockIdx.x; // h*Tq + qid
            const int qid = block % Tq;
            const int h = block / Tq;
            const float scale = rsqrtf(static_cast<float>(D));
            const float *qp = q + static_cast<size_t>(qid) * (H * D) + h * D;
            const float *up = u + h * D;
            const float *vp = v + h * D;
            for (int kid = threadIdx.x; kid < Tk; kid += blockDim.x)
            {
                const int pidx = kid + Tq - qid - 1;
                const float *kp = k + static_cast<size_t>(kid) * (H * D) + h * D;
                const float *pp = p + static_cast<size_t>(pidx) * (H * D) + h * D;
                float ac = 0.0f, bd = 0.0f;
                for (int d = 0; d < D; ++d)
                {
                    const float qv = qp[d];
                    ac += (qv + up[d]) * kp[d];
                    bd += (qv + vp[d]) * pp[d];
                }
                scores[(static_cast<size_t>(h) * Tq + qid) * Tk + kid] = (ac + bd) * scale;
            }
        }

        __global__ void softmax_rows_kernel(float *__restrict__ x, int rows, int cols)
        {
            const int row = blockIdx.x;
            float *p = x + static_cast<size_t>(row) * cols;
            __shared__ float sdata[32];
            float mx = -1e30f;
            for (int i = threadIdx.x; i < cols; i += blockDim.x)
                mx = fmaxf(mx, p[i]);
            for (int off = 16; off > 0; off >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if ((threadIdx.x & 31) == 0)
                sdata[threadIdx.x >> 5] = mx;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float v = (threadIdx.x < (blockDim.x + 31) / 32) ? sdata[threadIdx.x] : -1e30f;
                for (int off = 16; off > 0; off >>= 1)
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
                if (threadIdx.x == 0)
                    sdata[0] = v;
            }
            __syncthreads();
            const float maxv = sdata[0];
            float sum = 0.0f;
            for (int i = threadIdx.x; i < cols; i += blockDim.x)
            {
                const float e = expf(p[i] - maxv);
                p[i] = e;
                sum += e;
            }
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if ((threadIdx.x & 31) == 0)
                sdata[threadIdx.x >> 5] = sum;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float v = (threadIdx.x < (blockDim.x + 31) / 32) ? sdata[threadIdx.x] : 0.0f;
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (threadIdx.x == 0)
                    sdata[0] = v;
            }
            __syncthreads();
            const float inv = 1.0f / sdata[0];
            for (int i = threadIdx.x; i < cols; i += blockDim.x)
                p[i] *= inv;
        }

        __global__ void attn_plain_context_kernel(float *__restrict__ out,
                                                  const float *__restrict__ probs,
                                                  const float *__restrict__ v,
                                                  int B, int Tq, int Tk, int H, int D)
        {
            const int block = blockIdx.x; // (b*H + h)*Tq + qid
            const int qid = block % Tq;
            const int bh = block / Tq;
            const int h = bh % H;
            const int b = bh / H;
            const int d = threadIdx.x;
            if (d >= D)
                return;
            const float *pr = probs + (static_cast<size_t>(bh) * Tq + qid) * Tk;
            float acc = 0.0f;
            for (int kid = 0; kid < Tk; ++kid)
                acc += pr[kid] * v[(static_cast<size_t>(b) * Tk + kid) * (H * D) + h * D + d];
            out[(static_cast<size_t>(b) * Tq + qid) * (H * D) + h * D + d] = acc;
        }

        __global__ void attn_relpos_context_kernel(float *__restrict__ out,
                                                   const float *__restrict__ probs,
                                                   const float *__restrict__ v,
                                                   int Tq, int Tk, int H, int D)
        {
            const int block = blockIdx.x; // h*Tq + qid
            const int qid = block % Tq;
            const int h = block / Tq;
            const int d = threadIdx.x;
            if (d >= D)
                return;
            const float *pr = probs + (static_cast<size_t>(h) * Tq + qid) * Tk;
            float acc = 0.0f;
            for (int kid = 0; kid < Tk; ++kid)
                acc += pr[kid] * v[static_cast<size_t>(kid) * (H * D) + h * D + d];
            out[static_cast<size_t>(qid) * (H * D) + h * D + d] = acc;
        }


        __global__ void upsample_nearest_kernel(float *__restrict__ y, const float *__restrict__ x,
                                                int T, int C, int rate)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(T) * rate * C;
            if (idx >= total)
                return;
            const int c = static_cast<int>(idx % C);
            const size_t tmp = idx / C;
            const int t = static_cast<int>(tmp / rate);
            y[idx] = x[static_cast<size_t>(t) * C + c];
        }

        __global__ void build_dit_input_kernel(float *__restrict__ out, const float *__restrict__ x,
                                               const float *__restrict__ mu,
                                               const float *__restrict__ spk_proj, int T)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(2) * T * 320;
            if (idx >= total)
                return;
            const int c = static_cast<int>(idx % 320);
            const size_t tmp = idx / 320;
            const int t = static_cast<int>(tmp % T);
            const int b = static_cast<int>(tmp / T);
            float v = 0.0f;
            if (c < 80)
                v = x[static_cast<size_t>(t) * 80 + c];
            else if (b == 0)
            {
                if (c < 160)
                    v = mu[static_cast<size_t>(t) * 80 + (c - 80)];
                else if (c < 240)
                    v = spk_proj[c - 160];
            }
            out[idx] = v;
        }

        __global__ void cfg_update_kernel(float *__restrict__ x, const float *__restrict__ dphi,
                                          int T, float cfg, float dt)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(T) * 80;
            if (idx >= total)
                return;
            const float main = dphi[idx];
            const float uncond = dphi[total + idx];
            x[idx] += dt * ((1.0f + cfg) * main - cfg * uncond);
        }

        __global__ void im2col_kernel(float *__restrict__ col, const float *__restrict__ x,
                                      int T, int Cin, int K, int stride, int dilation,
                                      int left, int right, int pad_mode, int T_out)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(T_out) * Cin * K;
            if (idx >= total)
                return;
            const int k = static_cast<int>(idx % K);
            const size_t tmp = idx / K;
            const int ic = static_cast<int>(tmp % Cin);
            const int t_out = static_cast<int>(tmp / Cin);
            const int pos = t_out * stride + k * dilation - left;
            float v = 0.0f;
            if (pos >= 0 && pos < T)
                v = x[static_cast<size_t>(pos) * Cin + ic];
            else if (pad_mode == 1)
            {
                int p = pos;
                if (p < 0)
                    p = -p;
                else if (p >= T)
                    p = 2 * T - 2 - p;
                if (p >= 0 && p < T)
                    v = x[static_cast<size_t>(p) * Cin + ic];
            }
            col[idx] = v;
        }

        __global__ void stft16_kernel(float *__restrict__ spec, const float *__restrict__ source,
                                      int Ts, int TT, const float *__restrict__ tables)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = TT * 9;
            if (idx >= total)
                return;
            const int t = idx / 9;
            const int k = idx - t * 9;
            const float *win = tables;
            const float *cs = tables + 48;
            const float *sn = tables + 48 + 144;
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 16; ++n)
            {
                int pos = t * 4 + n - 8;
                if (pos < 0)
                    pos = -pos;
                else if (pos >= Ts)
                    pos = 2 * Ts - 2 - pos;
                const float v = source[pos] * win[n];
                re += v * cs[k * 16 + n];
                im += v * sn[k * 16 + n];
            }
            spec[t * 18 + k] = re;
            spec[t * 18 + 9 + k] = -im;
        }

        __global__ void post_istft_frames_kernel(float *__restrict__ tf,
                                                 const float *__restrict__ post_x, int TT,
                                                 const float *__restrict__ tables)
        {
            const int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= TT)
                return;
            const float *win = tables;
            const float *nyq = tables + 32;
            const float *cs = tables + 48;
            const float *sn = tables + 48 + 144;
            float re[9], im[9];
            const float *row = post_x + static_cast<size_t>(t) * 18;
            for (int k = 0; k < 9; ++k)
            {
                float mag = expf(row[k]);
                if (mag < 0.0f)
                    mag = 0.0f;
                if (mag > 100.0f)
                    mag = 100.0f;
                const float ang = sinf(row[9 + k]);
                re[k] = mag * cosf(ang);
                im[k] = mag * sinf(ang);
            }
            float *dst = tf + static_cast<size_t>(t) * 16;
            for (int n = 0; n < 16; ++n)
            {
                float mid = 0.0f;
                for (int k = 1; k <= 7; ++k)
                    mid += re[k] * cs[k * 16 + n] - im[k] * sn[k * 16 + n];
                float time = re[0] + re[8] * nyq[n] + 2.0f * mid;
                time *= (1.0f / 16.0f);
                time *= win[n];
                dst[n] = time;
            }
        }

        __global__ void post_istft_gather_kernel(float *__restrict__ out, const float *__restrict__ tf,
                                                 const float *__restrict__ win_sq, int TT, int pcm_len)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= pcm_len)
                return;
            const int pos = idx + 8;
            int t0 = 0;
            if (pos > 15)
                t0 = (pos - 15 + 3) / 4;
            int t1 = pos / 4;
            if (t1 >= TT)
                t1 = TT - 1;
            float y = 0.0f;
            float ws = 0.0f;
            for (int t = t0; t <= t1; ++t)
            {
                const int n = pos - t * 4;
                if (n < 0 || n >= 16)
                    continue;
                y += tf[static_cast<size_t>(t) * 16 + n];
                ws += win_sq[n];
            }
            if (ws < 1e-8f)
                ws = 1e-8f;
            float v = y / ws;
            if (v > 0.99f)
                v = 0.99f;
            if (v < -0.99f)
                v = -0.99f;
            out[idx] = v;
        }
    } // namespace

    void gather_rows(GpuCore *core, float *dst, const float *table, const int32_t *ids, int n, int channels)
    {
        const int total = n * channels;
        gather_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(dst, table, ids, n, channels);
        check_cuda(cudaGetLastError(), "gather_rows");
    }

    void linear(GpuCore *core, float *y, const float *x, const float *weight, const float *bias,
                int rows, int K, int N)
    {
        if (rows <= 0 || K <= 0 || N <= 0)
            return;
        const float alpha = 1.0f, beta = 0.0f;
        check_cublas(cublasSgemm(core->cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, K, &alpha,
                                 weight, K, x, K, &beta, y, N),
                     "linear sgemm");
        if (bias)
        {
            const int total = rows * N;
            add_bias_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(y, bias, rows, N);
            check_cuda(cudaGetLastError(), "linear bias");
        }
    }

    int conv1d_out_len(int T, int K, int stride, int dilation, int left, int right)
    {
        const int pad_len = T + left + right;
        const int eff = dilation * (K - 1) + 1;
        if (pad_len < eff)
            return 0;
        return (pad_len - eff) / stride + 1;
    }

    void conv1d(GpuCore *core, float *y, const float *x, const float *weight, const float *bias,
                int T, int Cin, int Cout, int K, int stride, int dilation, int left, int right,
                int pad_mode, int T_out)
    {
        const size_t nfilt = static_cast<size_t>(Cin) * K;
        const size_t col_elems = static_cast<size_t>(T_out) * nfilt;
        float *col = static_cast<float *>(gpu_alloc(core, col_elems * sizeof(float)));
        const size_t total = col_elems;
        im2col_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(
            col, x, T, Cin, K, stride, dilation, left, right, pad_mode, T_out);
        check_cuda(cudaGetLastError(), "im2col");
        const float alpha = 1.0f, beta = 0.0f;
        // y[T_out, Cout] = col[T_out, Cin*K] * weight[Cout, Cin*K]^T
        check_cublas(cublasSgemm(core->cublas, CUBLAS_OP_T, CUBLAS_OP_N, Cout, T_out,
                                 static_cast<int>(nfilt), &alpha, weight, static_cast<int>(nfilt),
                                 col, static_cast<int>(nfilt), &beta, y, Cout),
                     "conv sgemm");
        if (bias)
        {
            const int total2 = T_out * Cout;
            add_bias_kernel<<<(total2 + 255) / 256, 256, 0, core->stream>>>(y, bias, T_out, Cout);
            check_cuda(cudaGetLastError(), "conv bias");
        }
        gpu_free(core, col, col_elems * sizeof(float));
    }

    void add_bias_rows(GpuCore *core, float *y, const float *bias, int rows, int cols)
    {
        const int total = rows * cols;
        add_bias_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(y, bias, rows, cols);
        check_cuda(cudaGetLastError(), "add_bias_rows");
    }

    void add_inplace(GpuCore *core, float *a, const float *b, size_t n)
    {
        add_inplace_kernel<<<(n + 255) / 256, 256, 0, core->stream>>>(a, b, n);
        check_cuda(cudaGetLastError(), "add_inplace");
    }

    void add_scaled_rowvec(GpuCore *core, float *x, const float *delta, const float *gate,
                           int rows, int cols)
    {
        const int total = rows * cols;
        add_scaled_rowvec_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(x, delta, gate, rows, cols);
        check_cuda(cudaGetLastError(), "add_scaled_rowvec");
    }

    void scale_inplace(GpuCore *core, float *x, float scale, size_t n)
    {
        scale_kernel<<<(n + 255) / 256, 256, 0, core->stream>>>(x, scale, n);
        check_cuda(cudaGetLastError(), "scale_inplace");
    }

    void modulate_rows(GpuCore *core, float *y, const float *x, const float *shift,
                       const float *scale, int rows, int cols)
    {
        const int total = rows * cols;
        modulate_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(y, x, shift, scale, rows, cols);
        check_cuda(cudaGetLastError(), "modulate_rows");
    }

    void layernorm_rows(GpuCore *core, float *y, const float *x, const float *weight,
                        const float *bias, int rows, int cols, float eps)
    {
        layernorm_kernel<<<rows, 256, 0, core->stream>>>(y, x, weight, bias, rows, cols, eps);
        check_cuda(cudaGetLastError(), "layernorm_rows");
    }

    void l2_normalize(GpuCore *core, float *y, const float *x, int n, float eps)
    {
        l2norm_kernel<<<1, 256, 0, core->stream>>>(y, x, n, eps);
        check_cuda(cudaGetLastError(), "l2_normalize");
    }

    void gelu_out(GpuCore *core, float *y, const float *x, size_t n)
    {
        unary_kernel<0><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, 0.0f);
        check_cuda(cudaGetLastError(), "gelu_out");
    }
    void silu_out(GpuCore *core, float *y, const float *x, size_t n)
    {
        unary_kernel<1><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, 0.0f);
        check_cuda(cudaGetLastError(), "silu_out");
    }
    void elu_out(GpuCore *core, float *y, const float *x, size_t n)
    {
        unary_kernel<2><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, 0.0f);
        check_cuda(cudaGetLastError(), "elu_out");
    }
    void leaky_relu_out(GpuCore *core, float *y, const float *x, size_t n, float slope)
    {
        unary_kernel<3><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, slope);
        check_cuda(cudaGetLastError(), "leaky_relu_out");
    }
    void mish_out(GpuCore *core, float *y, const float *x, size_t n)
    {
        unary_kernel<4><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, 0.0f);
        check_cuda(cudaGetLastError(), "mish_out");
    }
    void tanh_out(GpuCore *core, float *y, const float *x, size_t n)
    {
        unary_kernel<5><<<(n + 255) / 256, 256, 0, core->stream>>>(y, x, n, 0.0f);
        check_cuda(cudaGetLastError(), "tanh_out");
    }

    void snake_out(GpuCore *core, float *y, const float *x, const float *alpha, int rows, int cols)
    {
        const int total = rows * cols;
        snake_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(y, x, alpha, rows, cols);
        check_cuda(cudaGetLastError(), "snake_out");
    }

    void attention_plain(GpuCore *core, float *out, const float *q, const float *k, const float *v,
                         int B, int Tq, int Tk, int H, int D)
    {
        const size_t score_elems = static_cast<size_t>(B) * H * Tq * Tk;
        float *scores = static_cast<float *>(gpu_alloc(core, score_elems * sizeof(float)));
        const int blocks = B * H * Tq;
        attn_plain_scores_kernel<<<blocks, 128, 0, core->stream>>>(scores, q, k, B, Tq, Tk, H, D);
        check_cuda(cudaGetLastError(), "attn_plain_scores");
        softmax_rows_kernel<<<blocks, 128, 0, core->stream>>>(scores, blocks, Tk);
        check_cuda(cudaGetLastError(), "attn_plain_softmax");
        attn_plain_context_kernel<<<blocks, 64, 0, core->stream>>>(out, scores, v, B, Tq, Tk, H, D);
        check_cuda(cudaGetLastError(), "attn_plain_context");
        gpu_free(core, scores, score_elems * sizeof(float));
    }

    void attention_relpos(GpuCore *core, float *out, const float *q, const float *k, const float *v,
                          const float *p, const float *pos_bias_u, const float *pos_bias_v,
                          int Tq, int Tk, int H, int D)
    {
        const size_t score_elems = static_cast<size_t>(H) * Tq * Tk;
        float *scores = static_cast<float *>(gpu_alloc(core, score_elems * sizeof(float)));
        const int blocks = H * Tq;
        attn_relpos_scores_kernel<<<blocks, 128, 0, core->stream>>>(scores, q, k, p, pos_bias_u,
                                                                     pos_bias_v, Tq, Tk, H, D);
        check_cuda(cudaGetLastError(), "attn_relpos_scores");
        softmax_rows_kernel<<<blocks, 128, 0, core->stream>>>(scores, blocks, Tk);
        check_cuda(cudaGetLastError(), "attn_relpos_softmax");
        attn_relpos_context_kernel<<<blocks, 64, 0, core->stream>>>(out, scores, v, Tq, Tk, H, D);
        check_cuda(cudaGetLastError(), "attn_relpos_context");
        gpu_free(core, scores, score_elems * sizeof(float));
    }

    void stft16(GpuCore *core, float *spec_out, const float *source, int Ts, int TT,
                const float *tables)
    {
        const int total = TT * 9;
        stft16_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(spec_out, source, Ts, TT, tables);
        check_cuda(cudaGetLastError(), "stft16");
    }

    void post_istft16(GpuCore *core, float *pcm_out, const float *post_x, int TT, int pcm_len,
                      const float *tables)
    {
        float *tf = static_cast<float *>(gpu_alloc(core, static_cast<size_t>(TT) * 16 * sizeof(float)));
        post_istft_frames_kernel<<<(TT + 127) / 128, 128, 0, core->stream>>>(tf, post_x, TT, tables);
        check_cuda(cudaGetLastError(), "post_istft_frames");
        post_istft_gather_kernel<<<(pcm_len + 255) / 256, 256, 0, core->stream>>>(
            pcm_out, tf, tables + 16, TT, pcm_len);
        check_cuda(cudaGetLastError(), "post_istft_gather");
        gpu_free(core, tf, static_cast<size_t>(TT) * 16 * sizeof(float));
    }

    void upsample_nearest(GpuCore *core, float *y, const float *x, int T, int C, int rate)
    {
        const size_t total = static_cast<size_t>(T) * rate * C;
        upsample_nearest_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(y, x, T, C, rate);
        check_cuda(cudaGetLastError(), "upsample_nearest");
    }

    void build_dit_input(GpuCore *core, float *out, const float *x, const float *mu,
                         const float *spk_proj, int T)
    {
        const size_t total = static_cast<size_t>(2) * T * 320;
        build_dit_input_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(out, x, mu, spk_proj, T);
        check_cuda(cudaGetLastError(), "build_dit_input");
    }

    void cfg_update(GpuCore *core, float *x, const float *dphi, int T, float cfg, float dt)
    {
        const size_t total = static_cast<size_t>(T) * 80;
        cfg_update_kernel<<<(total + 255) / 256, 256, 0, core->stream>>>(x, dphi, T, cfg, dt);
        check_cuda(cudaGetLastError(), "cfg_update");
    }
} // namespace lajilao::models::minicpm_o::t2w
