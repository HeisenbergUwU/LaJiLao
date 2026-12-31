// Cascade-3 elementwise, RMSNorm, and router kernels.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __global__ void __launch_bounds__(256) rmsnorm_f32_kernel(
            const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
            int n, float eps)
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
            for (int i = tid; i < n; i += 256)
                y[i] = x[i] * inv_s * w[i];
        }

        __global__ void __launch_bounds__(1024) rmsnorm_quant_q8_1_kernel(
            const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
            Q81 *__restrict__ out_q, int n, float eps)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[32];
            __shared__ float inv_s;
            float ss = 0.0f;
            for (int i = tid; i < n; i += 1024)
                ss = fmaf(x[i], x[i], ss);
            ss = warp_sum_all(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i)
                    total += red[i];
                inv_s = rsqrtf(total / static_cast<float>(n) + eps);
            }
            __syncthreads();
            for (int i = tid; i < n; i += 1024)
                y[i] = x[i] * inv_s * w[i];
            __syncthreads();
            const int blocks = n >> 5;
            for (int b = warp; b < blocks; b += 32)
            {
                const int idx = b * 32 + lane;
                const float v = idx < n ? y[idx] : 0.0f;
                write_q8_block_from_warp(v, lane, out_q + b);
            }
        }

        __global__ void __launch_bounds__(256) residual_add_kernel(float *__restrict__ h,
                                                                    const float *__restrict__ d,
                                                                    int n)
        {
            const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (i < n)
                h[i] += d[i];
        }

        __global__ void __launch_bounds__(256) relu2_quant_q8_1_kernel(
            const float *__restrict__ x, Q81 *__restrict__ out_q, int nb)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int b = static_cast<int>(blockIdx.x) * 8 + warp;
            if (b >= nb)
                return;
            const float v = x[b * 32 + lane];
            const float a = v > 0.0f ? v : 0.0f;
            write_q8_block_from_warp(a * a, lane, out_q + b);
        }

        // One block per router row (128 blocks x 128 threads).
        __global__ void __launch_bounds__(128) router_logits_f32_kernel(
            const float *__restrict__ w, const float *__restrict__ x,
            float *__restrict__ logits, int K)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *wrow = w + static_cast<size_t>(row) * K;
            float acc = 0.0f;
            for (int i = tid; i < K; i += 128)
                acc = fmaf(wrow[i], x[i], acc);
            acc = warp_sum_all(acc);
            __shared__ float red[4];
            if (lane == 0)
                red[warp] = acc;
            __syncthreads();
            if (tid == 0)
                logits[row] = red[0] + red[1] + red[2] + red[3];
        }

        __global__ void __launch_bounds__(128) router_topk_kernel(
            const float *__restrict__ logits, const float *__restrict__ bias, int n,
            int topk, float scale, int norm_topk, int32_t *__restrict__ ids,
            float *__restrict__ wts)
        {
            __shared__ float scores[128];
            __shared__ float red_v[2][4];
            __shared__ int32_t red_i[2][4];
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float myscore = 0.0f;
            float mysel = -INFINITY;
            if (tid < n)
            {
                const float s = sigmoid_f(logits[tid]);
                myscore = s;
                mysel = s + bias[tid];
                scores[tid] = s;
            }
            __syncthreads();
            float chosen_w[16];
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k)
            {
                float bv = mysel;
                int bi = tid;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi))
                    {
                        bv = ov;
                        bi = oi;
                    }
                }
                const int par = k & 1;
                if (lane == 0)
                {
                    red_v[par][warp] = bv;
                    red_i[par][warp] = bi;
                }
                __syncthreads();
                float gv = red_v[par][0];
                int gi = red_i[par][0];
#pragma unroll
                for (int w = 1; w < 4; ++w)
                {
                    if (red_v[par][w] > gv ||
                        (red_v[par][w] == gv && red_i[par][w] < gi))
                    {
                        gv = red_v[par][w];
                        gi = red_i[par][w];
                    }
                }
                if (tid == 0)
                {
                    ids[k] = gi;
                    chosen_w[k] = scores[gi];
                }
                if (tid == gi)
                    mysel = -INFINITY;
                sum += (tid == 0) ? scores[gi] : 0.0f;
            }
            if (tid == 0)
            {
                const float denom = norm_topk ? (sum + 1e-20f) : 1.0f;
                const float mult = scale / denom;
                for (int k = 0; k < topk; ++k)
                    wts[k] = chosen_w[k] * mult;
            }
        }

        // Fused F32 router GEMM + sigmoid top-k: 128 blocks compute logits,
        // the last block to finish runs the parallel top-k and resets counter.
        __global__ void __launch_bounds__(128) router_logits_topk_kernel(
            const float *__restrict__ w, const float *__restrict__ x,
            float *__restrict__ logits, const float *__restrict__ bias, int K, int n,
            int topk, float scale, int norm_topk, int32_t *__restrict__ ids,
            float *__restrict__ wts, int32_t *__restrict__ counter)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *wrow = w + static_cast<size_t>(row) * K;
            float acc = 0.0f;
            for (int i = tid; i < K; i += 128)
                acc = fmaf(wrow[i], x[i], acc);
            acc = warp_sum_all(acc);
            __shared__ float red[4];
            if (lane == 0)
                red[warp] = acc;
            __syncthreads();
            __shared__ int is_last;
            if (tid == 0)
            {
                logits[row] = red[0] + red[1] + red[2] + red[3];
                __threadfence();
                const int done = atomicAdd(counter, 1) + 1;
                is_last = (done == n);
            }
            __syncthreads();
            if (!is_last)
                return;
            __shared__ float scores[128];
            __shared__ float red_v[2][4];
            __shared__ int32_t red_i[2][4];
            float myscore = 0.0f;
            float mysel = -INFINITY;
            if (tid < n)
            {
                const float s = sigmoid_f(logits[tid]);
                myscore = s;
                mysel = s + bias[tid];
                scores[tid] = s;
            }
            __syncthreads();
            float chosen_w[16];
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k)
            {
                float bv = mysel;
                int bi = tid;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi))
                    {
                        bv = ov;
                        bi = oi;
                    }
                }
                const int par = k & 1;
                if (lane == 0)
                {
                    red_v[par][warp] = bv;
                    red_i[par][warp] = bi;
                }
                __syncthreads();
                float gv = red_v[par][0];
                int gi = red_i[par][0];
#pragma unroll
                for (int w = 1; w < 4; ++w)
                {
                    if (red_v[par][w] > gv ||
                        (red_v[par][w] == gv && red_i[par][w] < gi))
                    {
                        gv = red_v[par][w];
                        gi = red_i[par][w];
                    }
                }
                if (tid == 0)
                {
                    ids[k] = gi;
                    chosen_w[k] = scores[gi];
                }
                if (tid == gi)
                    mysel = -INFINITY;
                sum += (tid == 0) ? scores[gi] : 0.0f;
            }
            if (tid == 0)
            {
                const float denom = norm_topk ? (sum + 1e-20f) : 1.0f;
                const float mult = scale / denom;
                for (int k = 0; k < topk; ++k)
                    wts[k] = chosen_w[k] * mult;
                *counter = 0;
            }
            (void)myscore;
        }
    } // namespace

    void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                     cudaStream_t stream)
    {
        if (n <= 0 || (n % 32) != 0)
            throw std::invalid_argument("rmsnorm_f32: invalid n");
        set_device(device);
        rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(x, w, y, n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_f32", device);
    }

    void rmsnorm_quant_q8_1(const float *x, const float *w, float *y, Q81 *out_q, int n,
                            float eps, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 32) != 0)
            throw std::invalid_argument("rmsnorm_quant_q8_1: invalid n");
        set_device(device);
        rmsnorm_quant_q8_1_kernel<<<1, 1024, 0, stream>>>(x, w, y, out_q, n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_quant_q8_1", device);
    }

    void residual_add(float *h, const float *delta, int n, int device, cudaStream_t stream)
    {
        if (n <= 0)
            throw std::invalid_argument("residual_add: invalid n");
        set_device(device);
        residual_add_kernel<<<(n + 255) / 256, 256, 0, stream>>>(h, delta, n);
        check_launch(cudaGetLastError(), "residual_add", device);
    }

    void relu2_quant_q8_1(const float *x, Q81 *out_q, int n, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 32) != 0)
            throw std::invalid_argument("relu2_quant_q8_1: invalid n");
        const int nb = n / 32;
        set_device(device);
        relu2_quant_q8_1_kernel<<<(nb + 7) / 8, 256, 0, stream>>>(x, out_q, nb);
        check_launch(cudaGetLastError(), "relu2_quant_q8_1", device);
    }

    void router_logits_f32(const float *w, const float *x, float *logits, int K, int N,
                           int device, cudaStream_t stream)
    {
        if (K <= 0 || N <= 0 || N > 128)
            throw std::invalid_argument("router_logits_f32: invalid shape");
        set_device(device);
        router_logits_f32_kernel<<<N, 128, 0, stream>>>(w, x, logits, K);
        check_launch(cudaGetLastError(), "router_logits_f32", device);
    }

    void router_logits_topk_f32(const float *w, const float *x, float *logits,
                                const float *bias, int K, int n, int topk, float scale,
                                int norm_topk, int32_t *ids, float *wts,
                                int32_t *counter, int device, cudaStream_t stream)
    {
        if (K <= 0 || n <= 0 || n > 128 || topk <= 0 || topk > 16)
            throw std::invalid_argument("router_logits_topk_f32: invalid shape");
        set_device(device);
        router_logits_topk_kernel<<<n, 128, 0, stream>>>(w, x, logits, bias, K, n, topk,
                                                         scale, norm_topk, ids, wts,
                                                         counter);
        check_launch(cudaGetLastError(), "router_logits_topk_f32", device);
    }

    void router_topk(const float *logits, const float *bias, int n, int topk, float scale,
                     int norm_topk, int32_t *ids, float *wts, int device,
                     cudaStream_t stream)
    {
        if (n <= 0 || n > 128 || topk <= 0 || topk > 16)
            throw std::invalid_argument("router_topk: invalid shape");
        set_device(device);
        router_topk_kernel<<<1, 128, 0, stream>>>(logits, bias, n, topk, scale, norm_topk,
                                                  ids, wts);
        check_launch(cudaGetLastError(), "router_topk", device);
    }
} // namespace lajilao::models::cascade3::kernels
