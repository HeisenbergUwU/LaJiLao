// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- grouped RMSNorm + split Q8 ----------------
        // One block per stream; dim = 2048, block = 256 threads.
        __global__ void grouped_rmsnorm_split_kernel(const float *__restrict__ x,
                                                     const float *__restrict__ w,
                                                     float *__restrict__ xn_out,
                                                     int8_t *__restrict__ out_q,
                                                     uint16_t *__restrict__ out_d, int dim,
                                                     float eps)
        {
            const int stream = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int blocks = dim >> 5;
            float *buf = xn_out + static_cast<size_t>(stream) * dim;
            const float *xs = x + static_cast<size_t>(stream) * dim;
            const float *ws = w + static_cast<size_t>(stream) * dim;
            float ss = 0.0f;
            for (int i = tid; i < dim; i += static_cast<int>(blockDim.x))
            {
                const float v = xs[i];
                ss += v * v;
            }
            __shared__ float red[8];
            const int lane = tid & 31;
            const int warp = tid >> 5;
            ss = warp_sum(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv_rms;
            if (tid == 0)
            {
                float total = 0.0f;
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            const float inv = inv_rms;
            for (int i = tid; i < dim; i += static_cast<int>(blockDim.x))
            {
                const float v = xs[i] * inv * ws[i];
                buf[i] = v;
            }
            __syncthreads();
            int8_t *dst_q = out_q + static_cast<size_t>(stream) * dim;
            uint16_t *dst_d = out_d + static_cast<size_t>(stream) * blocks;
            for (int b = warp; b < blocks; b += 8)
            {
                const float v = buf[b * 32 + lane];
                write_split_block_from_warp(v, lane, dst_q + b * 32, dst_d + b);
            }
        }

        // silu(x / divisor) then split Q8; n multiple of 32; one warp per block.
        __global__ void silu_div_quantize_split_kernel(const float *__restrict__ x,
                                                       int8_t *__restrict__ out_q,
                                                       uint16_t *__restrict__ out_d,
                                                       float divisor)
        {
            const int blk = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int base = blk * 32;
            const float z = x[base + lane];
            const float v = (z / divisor) * sigmoidf_dev(z / divisor);
            write_split_block_from_warp(v, lane, out_q + base, out_d + blk);
        }

        // SwiGLU + split Q8: one warp per 32-value block.
        __global__ void swiglu_quantize_split_kernel(const float *__restrict__ gate,
                                                     const float *__restrict__ up,
                                                     int8_t *__restrict__ out_q,
                                                     uint16_t *__restrict__ out_d)
        {
            const int blk = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int i = blk * 32 + lane;
            const float g = gate[i];
            const float u = up[i];
            const float v = (g * sigmoidf_dev(g)) * u;
            write_split_block_from_warp(v, lane, out_q + blk * 32, out_d + blk);
        }

        __global__ void grouped_rmsnorm_split_batch_kernel(
            const float *__restrict__ x, const float *__restrict__ w,
            float *__restrict__ xn_out, int8_t *__restrict__ out_q,
            uint16_t *__restrict__ out_d, int hc, int dim, float eps)
        {
            const int t = static_cast<int>(blockIdx.x) / hc;
            const int c = static_cast<int>(blockIdx.x) % hc;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int blocks = dim >> 5;
            const size_t idx = static_cast<size_t>(t * hc + c);
            const float *xs = x + idx * dim;
            const float *ws = w + static_cast<size_t>(c) * dim;
            float *xs_out = xn_out + idx * dim;
            float ss = 0.0f;
            for (int i = tid; i < dim; i += 256)
                ss = fmaf(xs[i], xs[i], ss);
            __shared__ float red[8];
            ss = warp_sum(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float total = 0.0f;
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv = rsqrtf(total / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            const float iv = inv;
            for (int i = tid; i < dim; i += 256)
                xs_out[i] = xs[i] * iv * ws[i];
            __syncthreads();
            int8_t *dst_q = out_q + idx * dim;
            uint16_t *dst_d = out_d + idx * blocks;
            for (int b = warp; b < blocks; b += 8)
            {
                const float v = xs_out[b * 32 + lane];
                write_split_block_from_warp(v, lane, dst_q + b * 32, dst_d + b);
            }
        }

        __global__ void swiglu_quantize_split_batch_kernel(const float *__restrict__ gu,
                                                           int8_t *__restrict__ out_q,
                                                           uint16_t *__restrict__ out_d)
        {
            const int t = static_cast<int>(blockIdx.y);
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int blk = static_cast<int>(blockIdx.x) * 8 + warp;
            if (blk >= 16)
                return;
            const int i = blk * 32 + lane;
            const float *gut = gu + static_cast<size_t>(t) * 1024u;
            const float g = gut[i];
            const float u = gut[512 + i];
            const float v = (g * sigmoidf_dev(g)) * u;
            write_split_block_from_warp(v, lane, out_q + static_cast<size_t>(t) * 512u + blk * 32,
                                        out_d + static_cast<size_t>(t) * 16u + blk);
        }

    } // namespace

    void grouped_rmsnorm_split(const float *x, const float *w, float *xn_out, int8_t *out_q,
                               uint16_t *out_d, int streams, int dim, float eps, int device,
                               cudaStream_t stream)
    {
        if (dim <= 0 || (dim % 32) != 0)
            throw std::invalid_argument("grouped_rmsnorm_split: dim must be a multiple of 32");
        DeviceGuard guard(device, "grouped_rmsnorm_split");
        grouped_rmsnorm_split_kernel<<<streams, 256, 0, stream>>>(x, w, xn_out, out_q, out_d, dim,
                                                                  eps);
        QWEN4_CHECK(cudaGetLastError(), "grouped_rmsnorm_split launch", device);
    }

    void silu_div_quantize_split(const float *x, int8_t *out_q, uint16_t *out_d, float divisor,
                                 int n, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 256) != 0)
            throw std::invalid_argument("silu_div_quantize_split: n must be a positive multiple of 256");
        const int blocks = n / 32;
        DeviceGuard guard(device, "silu_div_quantize_split");
        silu_div_quantize_split_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(x, out_q, out_d,
                                                                              divisor);
        QWEN4_CHECK(cudaGetLastError(), "silu_div_quantize_split launch", device);
    }

    void swiglu_quantize_split(const float *gate, const float *up, int8_t *out_q,
                               uint16_t *out_d, int n, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 256) != 0)
            throw std::invalid_argument("swiglu_quantize_split: n must be a multiple of 256");
        const int blocks = n / 32;
        DeviceGuard guard(device, "swiglu_quantize_split");
        swiglu_quantize_split_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(gate, up, out_q,
                                                                            out_d);
        QWEN4_CHECK(cudaGetLastError(), "swiglu_quantize_split launch", device);
    }

    void grouped_rmsnorm_split_batch(const float *x, const float *w, float *xn_out,
                                     int8_t *out_q, uint16_t *out_d, int hc, int dim, float eps,
                                     int T, int device, cudaStream_t stream)
    {
        if (hc <= 0 || dim <= 0 || (dim % 32) != 0 || T <= 0)
            throw std::invalid_argument("grouped_rmsnorm_split_batch: invalid shape");
        DeviceGuard guard(device, "grouped_rmsnorm_split_batch");
        grouped_rmsnorm_split_batch_kernel<<<T * hc, 256, 0, stream>>>(
            x, w, xn_out, out_q, out_d, hc, dim, eps);
        QWEN4_CHECK(cudaGetLastError(), "grouped_rmsnorm_split_batch launch", device);
    }

    void swiglu_quantize_split_batch(const float *gu, int8_t *out_q, uint16_t *out_d, int T,
                                     int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "swiglu_quantize_split_batch");
        swiglu_quantize_split_batch_kernel<<<dim3(2, T), 256, 0, stream>>>(gu, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "swiglu_quantize_split_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
