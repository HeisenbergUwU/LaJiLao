// MiniCPM-o 5.5 Talker sm_75 kernels (Turing, FP16 weights + FP32 accumulation).
// No BF16/TF32/FP8/TMA/cp.async; only CUDA cores and __shfl_* reductions.
#include "lajilao/core/device.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_talker.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace lajilao::models::minicpm_o::talker_kernels
{
    namespace
    {
        void check_launch(cudaError_t err, const char *op, int device)
        {
            if (err == cudaSuccess)
                return;
            throw std::runtime_error("MiniCPM-o Talker CUDA error in " + std::string(op) +
                                     " (device=" + std::to_string(device) + "): " +
                                     cudaGetErrorString(err));
        }

        __device__ __forceinline__ float warp_sum_all(float v)
        {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            return v;
        }

        __device__ __forceinline__ float warp_max_all(float v)
        {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
            return v;
        }

        // y[row] = dot(W[row], x) (+ bias[row]) (optionally ReLU).
        // W is F16 row-major [N, K], x is FP32 [K], accumulation is FP32.
        template <bool HasBias, bool Relu>
        __global__ void __launch_bounds__(256) gemv_f16_kernel(
            const __half *__restrict__ w, const float *__restrict__ x,
            const float *__restrict__ bias, float *__restrict__ y, int K, int N)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;

            const __half *wrow = w + static_cast<size_t>(row) * static_cast<size_t>(K);
            float acc = 0.0f;
            const int vecs = K >> 3; // 8 halves (16 bytes) per lane load
            for (int v = lane; v < vecs; v += 32)
            {
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(wrow) + v);
                const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                const float2 f2 = __half22float2(h2[2]);
                const float2 f3 = __half22float2(h2[3]);
                const int base = v << 3;
                const float4 x0 = *reinterpret_cast<const float4 *>(x + base);
                const float4 x1 = *reinterpret_cast<const float4 *>(x + base + 4);
                acc = fmaf(f0.x, x0.x, acc);
                acc = fmaf(f0.y, x0.y, acc);
                acc = fmaf(f1.x, x0.z, acc);
                acc = fmaf(f1.y, x0.w, acc);
                acc = fmaf(f2.x, x1.x, acc);
                acc = fmaf(f2.y, x1.y, acc);
                acc = fmaf(f3.x, x1.z, acc);
                acc = fmaf(f3.y, x1.w, acc);
            }
            acc = warp_sum_all(acc);
            if (lane == 0)
            {
                float val = acc;
                if constexpr (HasBias)
                    val += bias[row];
                if constexpr (Relu)
                    val = val > 0.0f ? val : 0.0f;
                y[row] = val;
            }
        }

        __global__ void __launch_bounds__(256) rmsnorm_f32_kernel(
            const float *__restrict__ x, const float *__restrict__ w,
            float *__restrict__ y, int n, float eps)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            __shared__ float inv_s;
            float ss = 0.0f;
            for (int i = tid; i < n; i += 256)
                ss = fmaf(x[i], x[i], ss);
            ss = warp_sum_all(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv_s = rsqrtf(total / static_cast<float>(n) + eps);
            }
            __syncthreads();
            const float inv = inv_s;
            for (int i = tid; i < n; i += 256)
                y[i] = x[i] * inv * w[i];
        }

        // L2 normalize in place using PyTorch F.normalize semantics:
        // denom = max(sqrt(sum(x^2)), eps); x /= denom.
        __global__ void __launch_bounds__(256) l2norm_inplace_kernel(
            float *__restrict__ x, int n, float eps)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            __shared__ float inv_norm;
            float ss = 0.0f;
            for (int i = tid; i < n; i += 256)
                ss = fmaf(x[i], x[i], ss);
            ss = warp_sum_all(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                float norm = sqrtf(total);
                if (norm < eps)
                    norm = eps;
                inv_norm = 1.0f / norm;
            }
            __syncthreads();
            const float inv = inv_norm;
            for (int i = tid; i < n; i += 256)
                x[i] *= inv;
        }

        __global__ void silu_mul_kernel(const float *__restrict__ gate,
                                        const float *__restrict__ up,
                                        float *__restrict__ out, int n)
        {
            const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (i < n)
            {
                const float g = gate[i];
                out[i] = (g / (1.0f + expf(-g))) * up[i];
            }
        }

        __global__ void residual_add_kernel(float *__restrict__ h, const float *__restrict__ x,
                                            int n)
        {
            const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (i < n)
                h[i] += x[i];
        }

        // out = f16_row(table[id]) (+ add if non-null).
        __global__ void embed_f16_row_kernel(const __half *__restrict__ table, int32_t id,
                                             const float *__restrict__ add,
                                             float *__restrict__ out, int dim)
        {
            const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (i < dim)
            {
                const float v =
                    __half2float(table[static_cast<size_t>(id) * static_cast<size_t>(dim) + i]);
                out[i] = add ? (v + add[i]) : v;
            }
        }

        // Split-half RoPE (Llama HF rotate_half layout):
        // pair (j, j + head_dim/2) rotated by pos * inv_freq[j].
        __global__ void rope_qk_kernel(float *__restrict__ q, float *__restrict__ k, int pos,
                                       const float *__restrict__ inv_freq, int heads,
                                       int head_dim)
        {
            const int half = head_dim >> 1;
            const int total = heads * half;
            for (int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                           static_cast<int>(threadIdx.x);
                 idx < total;
                 idx += static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x))
            {
                const int h = idx / half;
                const int j = idx % half;
                const float angle = static_cast<float>(pos) * inv_freq[j];
                const float c = cosf(angle);
                const float s = sinf(angle);
                const int i0 = h * head_dim + j;
                const int i1 = i0 + half;
                const float q0 = q[i0];
                const float q1 = q[i1];
                q[i0] = q0 * c - q1 * s;
                q[i1] = q1 * c + q0 * s;
                const float k0 = k[i0];
                const float k1 = k[i1];
                k[i0] = k0 * c - k1 * s;
                k[i1] = k1 * c + k0 * s;
            }
        }

        // KV layout per layer: [head][capacity][head_dim].
        __global__ void store_kv_kernel(float *__restrict__ k_base, float *__restrict__ v_base,
                                        const float *__restrict__ k, const float *__restrict__ v,
                                        int pos, int heads, int head_dim, int capacity)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            if (h >= heads || d >= head_dim)
                return;
            const size_t off = (static_cast<size_t>(h) * static_cast<size_t>(capacity) +
                                static_cast<size_t>(pos)) *
                                   static_cast<size_t>(head_dim) +
                               static_cast<size_t>(d);
            const size_t src = static_cast<size_t>(h) * static_cast<size_t>(head_dim) +
                               static_cast<size_t>(d);
            k_base[off] = k[src];
            v_base[off] = v[src];
        }

        // Single-query attention over cached K/V[0..pos] with FP32 softmax.
        __global__ void __launch_bounds__(128) attention_kernel(
            const float *__restrict__ q, const float *__restrict__ k_base,
            const float *__restrict__ v_base, int len, int head_dim, int capacity,
            float scale, float *__restrict__ out)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const float *qh = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
            const float *kb = k_base + static_cast<size_t>(h) * static_cast<size_t>(capacity) *
                                           static_cast<size_t>(head_dim);
            const float *vb = v_base + static_cast<size_t>(h) * static_cast<size_t>(capacity) *
                                           static_cast<size_t>(head_dim);
            extern __shared__ float s_scores[];
            __shared__ float s_red[4];

            for (int j = tid; j < len; j += 128)
            {
                const float *kj = kb + static_cast<size_t>(j) * static_cast<size_t>(head_dim);
                float dot = 0.0f;
#pragma unroll
                for (int d = 0; d < 64; ++d)
                    dot = fmaf(qh[d], kj[d], dot);
                s_scores[j] = dot * scale;
            }
            __syncthreads();

            float local_max = -INFINITY;
            for (int j = tid; j < len; j += 128)
                local_max = fmaxf(local_max, s_scores[j]);
            local_max = warp_max_all(local_max);
            if ((tid & 31) == 0)
                s_red[tid >> 5] = local_max;
            __syncthreads();
            if (tid == 0)
            {
                float m = s_red[0];
                s_red[1] = fmaxf(s_red[1], s_red[2]);
                s_red[1] = fmaxf(s_red[1], s_red[3]);
                s_red[0] = fmaxf(m, s_red[1]);
            }
            __syncthreads();
            const float maxv = s_red[0];

            float local_sum = 0.0f;
            for (int j = tid; j < len; j += 128)
            {
                const float p = expf(s_scores[j] - maxv);
                s_scores[j] = p;
                local_sum += p;
            }
            local_sum = warp_sum_all(local_sum);
            if ((tid & 31) == 0)
                s_red[tid >> 5] = local_sum;
            __syncthreads();
            if (tid == 0)
            {
                s_red[0] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            }
            __syncthreads();
            const float inv_sum = 1.0f / s_red[0];
            for (int j = tid; j < len; j += 128)
                s_scores[j] *= inv_sum;
            __syncthreads();

            if (tid < head_dim)
            {
                float acc = 0.0f;
                for (int j = 0; j < len; ++j)
                    acc = fmaf(s_scores[j],
                               vb[static_cast<size_t>(j) * static_cast<size_t>(head_dim) +
                                  static_cast<size_t>(tid)],
                               acc);
                out[static_cast<size_t>(h) * static_cast<size_t>(head_dim) +
                    static_cast<size_t>(tid)] = acc;
            }
        }

        __global__ void grow_kv_kernel(const float *__restrict__ old_k,
                                       const float *__restrict__ old_v,
                                       float *__restrict__ new_k, float *__restrict__ new_v,
                                       int layers, int heads, int old_cap, int new_cap,
                                       int head_dim)
        {
            const size_t total = static_cast<size_t>(layers) * static_cast<size_t>(heads) *
                                 static_cast<size_t>(old_cap) * static_cast<size_t>(head_dim);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total; idx += static_cast<size_t>(blockDim.x) * gridDim.x)
            {
                size_t t = idx;
                const size_t d = t % static_cast<size_t>(head_dim);
                t /= static_cast<size_t>(head_dim);
                const size_t p = t % static_cast<size_t>(old_cap);
                t /= static_cast<size_t>(old_cap);
                const size_t h = t % static_cast<size_t>(heads);
                t /= static_cast<size_t>(heads);
                const size_t l = t;
                const size_t src = (((l * heads + h) * old_cap + p) * head_dim + d);
                const size_t dst = (((l * heads + h) * new_cap + p) * head_dim + d);
                new_k[dst] = old_k[src];
                new_v[dst] = old_v[src];
            }
        }
    } // namespace

    void gemv_f16(const void *w_f16, const float *x, const float *bias, float *y, int K, int N,
                  bool relu, int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 8) != 0 || N <= 0)
            throw std::invalid_argument("MiniCPM-o Talker gemv_f16: invalid shape");
        Device(device).set_current();
        const int blocks = (N + 7) / 8;
        const __half *w = static_cast<const __half *>(w_f16);
        if (bias)
        {
            if (relu)
                gemv_f16_kernel<true, true><<<blocks, 256, 0, stream>>>(w, x, bias, y, K, N);
            else
                gemv_f16_kernel<true, false><<<blocks, 256, 0, stream>>>(w, x, bias, y, K, N);
        }
        else
        {
            gemv_f16_kernel<false, false><<<blocks, 256, 0, stream>>>(w, x, nullptr, y, K, N);
        }
        check_launch(cudaGetLastError(), "gemv_f16", device);
    }

    void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                     cudaStream_t stream)
    {
        Device(device).set_current();
        rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(x, w, y, n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_f32", device);
    }

    void l2norm_inplace(float *x, int n, float eps, int device, cudaStream_t stream)
    {
        Device(device).set_current();
        l2norm_inplace_kernel<<<1, 256, 0, stream>>>(x, n, eps);
        check_launch(cudaGetLastError(), "l2norm_inplace", device);
    }

    void silu_mul(const float *gate, const float *up, float *out, int n, int device,
                  cudaStream_t stream)
    {
        Device(device).set_current();
        const int blocks = (n + 255) / 256;
        silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, n);
        check_launch(cudaGetLastError(), "silu_mul", device);
    }

    void residual_add(float *h, const float *x, int n, int device, cudaStream_t stream)
    {
        Device(device).set_current();
        const int blocks = (n + 255) / 256;
        residual_add_kernel<<<blocks, 256, 0, stream>>>(h, x, n);
        check_launch(cudaGetLastError(), "residual_add", device);
    }

    void embed_f16_row(const void *table_f16, int32_t id, const float *add, float *out, int dim,
                       int device, cudaStream_t stream)
    {
        Device(device).set_current();
        const int blocks = (dim + 255) / 256;
        embed_f16_row_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const __half *>(table_f16), id, add, out, dim);
        check_launch(cudaGetLastError(), "embed_f16_row", device);
    }

    void rope_qk(float *q, float *k, int pos, const float *inv_freq, int heads, int head_dim,
                 int device, cudaStream_t stream)
    {
        Device(device).set_current();
        const int total = heads * (head_dim / 2);
        const int threads = 256;
        const int blocks = (total + threads - 1) / threads;
        rope_qk_kernel<<<blocks, threads, 0, stream>>>(q, k, pos, inv_freq, heads, head_dim);
        check_launch(cudaGetLastError(), "rope_qk", device);
    }

    void store_kv(float *k_base, float *v_base, const float *k, const float *v, int pos,
                  int heads, int head_dim, int capacity, int device, cudaStream_t stream)
    {
        Device(device).set_current();
        store_kv_kernel<<<heads, head_dim, 0, stream>>>(k_base, v_base, k, v, pos, heads,
                                                        head_dim, capacity);
        check_launch(cudaGetLastError(), "store_kv", device);
    }

    void attention(const float *q, const float *k_base, const float *v_base, int pos, int heads,
                   int head_dim, int capacity, float scale, float *out, int device,
                   cudaStream_t stream)
    {
        const int len = pos + 1;
        if (len <= 0 || len > capacity || len > 4096)
            throw std::invalid_argument("MiniCPM-o Talker attention: invalid position");
        Device(device).set_current();
        const size_t smem = static_cast<size_t>(len) * sizeof(float);
        attention_kernel<<<heads, 128, smem, stream>>>(q, k_base, v_base, len, head_dim, capacity,
                                                       scale, out);
        check_launch(cudaGetLastError(), "attention", device);
    }

    void grow_kv(const float *old_k, const float *old_v, float *new_k, float *new_v, int layers,
                 int heads, int old_cap, int new_cap, int head_dim, int device,
                 cudaStream_t stream)
    {
        if (old_cap <= 0)
            return;
        Device(device).set_current();
        const size_t total = static_cast<size_t>(layers) * static_cast<size_t>(heads) *
                             static_cast<size_t>(old_cap) * static_cast<size_t>(head_dim);
        const int blocks = static_cast<int>((total + 255) / 256);
        grow_kv_kernel<<<blocks, 256, 0, stream>>>(old_k, old_v, new_k, new_v, layers, heads,
                                                   old_cap, new_cap, head_dim);
        check_launch(cudaGetLastError(), "grow_kv", device);
    }
} // namespace lajilao::models::minicpm_o::talker_kernels
