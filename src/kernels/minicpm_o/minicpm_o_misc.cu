// MiniCPM-o 5.5 Thinker elementwise / normalization kernels.
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "minicpm_o_common.cuh"

namespace lajilao::models::minicpm_o::kernels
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

        // Fused RMSNorm + Q8_1 quantization (block 256, n <= 2048 multiple of 32).
        __global__ void __launch_bounds__(256) rmsnorm_quant_q8_1_kernel(
            const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
            Q81Raw *__restrict__ out_q, int n, float eps)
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
            __syncthreads();
            const int blocks = n >> 5;
            for (int b = warp; b < blocks; b += 8)
            {
                const int idx = b * 32 + lane;
                const float v = (idx < n) ? y[idx] : 0.0f;
                write_q81_from_warp(v, lane, out_q + b);
            }
        }

        // Fused residual(h += delta) + RMSNorm + Q8_1 quantization.
        __global__ void __launch_bounds__(256) residual_rmsnorm_q8_1_kernel(
            float *__restrict__ h, const float *__restrict__ delta,
            const float *__restrict__ w, float *__restrict__ y, Q81Raw *__restrict__ out_q,
            int n, float eps)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            __shared__ float inv_s;
            float ss = 0.0f;
            for (int i = tid; i < n; i += 256)
            {
                const float v = h[i] + delta[i];
                h[i] = v;
                ss = fmaf(v, v, ss);
            }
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
                y[i] = h[i] * inv_s * w[i];
            __syncthreads();
            const int blocks = n >> 5;
            for (int b = warp; b < blocks; b += 8)
            {
                const int idx = b * 32 + lane;
                const float v = (idx < n) ? y[idx] : 0.0f;
                write_q81_from_warp(v, lane, out_q + b);
            }
        }

        // gate_up layout: [gate(n), up(n)] -> Q8_1(silu(gate) * up).
        __global__ void __launch_bounds__(256) swiglu_quant_q8_1_kernel(
            const float *__restrict__ gu, Q81Raw *__restrict__ out_q, int n)
        {
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int blocks = n >> 5;
            for (int b = warp; b < blocks; b += 8)
            {
                const int i = b * 32 + lane;
                const float g = gu[i];
                const float u = gu[n + i];
                const float v = silu_f(g) * u;
                write_q81_from_warp(v, lane, out_q + b);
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

        __global__ void silu_mul_kernel(const float *__restrict__ gate,
                                        const float *__restrict__ up, float *__restrict__ out, int n)
        {
            const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (i < n)
                out[i] = silu_f(gate[i]) * up[i];
        }

        __global__ void tp_signal_flag_kernel(int32_t *flag, const int32_t *epoch_dev)
        {
            if (threadIdx.x == 0)
            {
                const int epoch = *reinterpret_cast<const volatile int32_t *>(epoch_dev);
                __threadfence_system();
                *reinterpret_cast<volatile int32_t *>(flag) = epoch;
            }
        }

        __device__ __forceinline__ void tp_wait_peer(const int32_t *peer_flag,
                                                     const int32_t *epoch_dev)
        {
            if (threadIdx.x == 0)
            {
                const int epoch = *reinterpret_cast<const volatile int32_t *>(epoch_dev);
                const volatile int32_t *f = peer_flag;
                while (*f < epoch)
                {
                }
                __threadfence_system();
            }
            __syncthreads();
        }

        __device__ __forceinline__ float4 ld_cv4(const float4 *p)
        {
            float4 r;
            asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                         : "l"(p));
            return r;
        }

        __device__ __forceinline__ float4 add4(const float4 &a, const float4 &b,
                                               const float4 &c)
        {
            return make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z,
                               a.w + b.w + c.w);
        }

        __global__ void __launch_bounds__(512) tp_allreduce_residual_rmsnorm_q8_1_kernel(
            float *__restrict__ h, const float *__restrict__ p0, const float *__restrict__ p1,
            const float *__restrict__ w, float *__restrict__ y, Q81Raw *__restrict__ out_q,
            const int32_t *__restrict__ peer_flag, const int32_t *__restrict__ epoch_dev, int n,
            float eps)
        {
            tp_wait_peer(peer_flag, epoch_dev);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[16];
            __shared__ float inv_s;
            __shared__ __align__(16) float s_xn[2048];
            const int i = tid * 4;
            const float4 v = add4(*reinterpret_cast<const float4 *>(h + i),
                                  ld_cv4(reinterpret_cast<const float4 *>(p0 + i)),
                                  ld_cv4(reinterpret_cast<const float4 *>(p1 + i)));
            *reinterpret_cast<float4 *>(h + i) = v;
            float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            ss = warp_sum_all(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k)
                    total += red[k];
                inv_s = rsqrtf(total / 2048.0f + eps);
            }
            __syncthreads();
            const float inv = inv_s;
            const float4 wv = *reinterpret_cast<const float4 *>(w + i);
            const float4 nv = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z,
                                          v.w * inv * wv.w);
            *reinterpret_cast<float4 *>(y + i) = nv;
            *reinterpret_cast<float4 *>(s_xn + i) = nv;
            __syncthreads();
            const int blocks = n >> 5;
            for (int b = warp; b < blocks; b += 16)
            {
                const int idx = b * 32 + lane;
                write_q81_from_warp(s_xn[idx], lane, out_q + b);
            }
        }

        __global__ void __launch_bounds__(256) tp_allreduce_residual_kernel(
            float *__restrict__ h, const float *__restrict__ p0, const float *__restrict__ p1,
            const int32_t *__restrict__ peer_flag, const int32_t *__restrict__ epoch_dev, int n)
        {
            tp_wait_peer(peer_flag, epoch_dev);
            const int tid = static_cast<int>(threadIdx.x);
            for (int i = tid; i < n; i += 256)
                h[i] += __ldcv(p0 + i) + __ldcv(p1 + i);
        }
    } // namespace

    void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                     cudaStream_t stream)
    {
        set_device(device);
        rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(x, w, y, n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_f32", device);
    }

    void residual_add(float *h, const float *x, int n, int device, cudaStream_t stream)
    {
        set_device(device);
        const int blocks = (n + 255) / 256;
        residual_add_kernel<<<blocks, 256, 0, stream>>>(h, x, n);
        check_launch(cudaGetLastError(), "residual_add", device);
    }

    void silu_mul(const float *gate, const float *up, float *out, int n, int device,
                  cudaStream_t stream)
    {
        set_device(device);
        const int blocks = (n + 255) / 256;
        silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, n);
        check_launch(cudaGetLastError(), "silu_mul", device);
    }

    void rmsnorm_quant_q8_1(const float *x, const float *w, float *y, void *out_q81, int n,
                            float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        rmsnorm_quant_q8_1_kernel<<<1, 256, 0, stream>>>(
            x, w, y, static_cast<Q81Raw *>(out_q81), n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_quant_q8_1", device);
    }

    void residual_rmsnorm_q8_1(float *h, const float *delta, const float *w, float *y,
                               void *out_q81, int n, float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        residual_rmsnorm_q8_1_kernel<<<1, 256, 0, stream>>>(
            h, delta, w, y, static_cast<Q81Raw *>(out_q81), n, eps);
        check_launch(cudaGetLastError(), "residual_rmsnorm_q8_1", device);
    }

    void swiglu_quant_q8_1(const float *gate_up, void *out_q81, int n, int device,
                           cudaStream_t stream)
    {
        set_device(device);
        swiglu_quant_q8_1_kernel<<<1, 256, 0, stream>>>(
            gate_up, static_cast<Q81Raw *>(out_q81), n);
        check_launch(cudaGetLastError(), "swiglu_quant_q8_1", device);
    }


    void tp_signal_flag(int32_t *flag, const int32_t *epoch_dev, int device,
                        cudaStream_t stream)
    {
        set_device(device);
        tp_signal_flag_kernel<<<1, 32, 0, stream>>>(flag, epoch_dev);
        check_launch(cudaGetLastError(), "tp_signal_flag", device);
    }

    void tp_allreduce_residual_rmsnorm_q8_1(float *h, const float *partial_rank0,
                                            const float *partial_rank1, const float *w, float *y,
                                            void *out_q81, const int32_t *peer_flag,
                                            const int32_t *epoch_dev, int n, float eps,
                                            int device, cudaStream_t stream)
    {
        if (n != 2048)
            throw std::invalid_argument("tp_allreduce_residual_rmsnorm_q8_1 expects n=2048");
        set_device(device);
        tp_allreduce_residual_rmsnorm_q8_1_kernel<<<1, 512, 0, stream>>>(
            h, partial_rank0, partial_rank1, w, y, static_cast<Q81Raw *>(out_q81), peer_flag,
            epoch_dev, n, eps);
        check_launch(cudaGetLastError(), "tp_allreduce_residual_rmsnorm_q8_1", device);
    }

    void tp_allreduce_residual(float *h, const float *partial_rank0,
                               const float *partial_rank1, const int32_t *peer_flag,
                               const int32_t *epoch_dev, int n, int device, cudaStream_t stream)
    {
        set_device(device);
        tp_allreduce_residual_kernel<<<1, 256, 0, stream>>>(h, partial_rank0, partial_rank1,
                                                            peer_flag, epoch_dev, n);
        check_launch(cudaGetLastError(), "tp_allreduce_residual", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
