// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // Fused router projection (F32 GEMV, float4) + top-k softmax + shared gate.
        // grid = ceil(N/8) blocks x 256 threads; last block runs the 256-way top-k.
        __global__ void router_gemv_topk_kernel(const float *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ logits, int K, int N,
                                                int32_t *__restrict__ ids_out,
                                                float *__restrict__ w_out,
                                                float *__restrict__ sg_out,
                                                int32_t *__restrict__ counter)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row < N)
            {
                const float *wrow = w + static_cast<size_t>(row) * K;
                float acc = 0.0f;
#pragma unroll
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 wv = *reinterpret_cast<const float4 *>(wrow + k);
                    const float4 xv = *reinterpret_cast<const float4 *>(x + k);
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                    acc = fmaf(wv.z, xv.z, acc);
                    acc = fmaf(wv.w, xv.w, acc);
                }
                acc = warp_sum(acc);
                if (lane == 0)
                    logits[row] = acc;
            }
            __threadfence();
            __syncthreads();
            __shared__ int is_last;
            if (tid == 0)
            {
                const int done = atomicAdd(counter, 1) + 1;
                is_last = (done == static_cast<int>(gridDim.x));
                if (is_last)
                    *counter = 0;
            }
            __syncthreads();
            if (!is_last)
                return;
            __shared__ float sp[256];
            __shared__ float red[8];
            const float lg = logits[tid];
            float mx = warp_max(lg);
            if (lane == 0)
                red[warp] = mx;
            __syncthreads();
            if (tid == 0)
            {
                float m = red[0];
                for (int i = 1; i < 8; ++i)
                    m = fmaxf(m, red[i]);
                red[0] = m;
            }
            __syncthreads();
            const float m = red[0];
            const float ex = expf(lg - m);
            float sm = warp_sum(ex);
            if (lane == 0)
                red[warp] = sm;
            __syncthreads();
            if (tid == 0)
            {
                float s = 0.0f;
                for (int i = 0; i < 8; ++i)
                    s += red[i];
                red[0] = s;
            }
            __syncthreads();
            sp[tid] = ex / red[0];
            if (tid == 0)
                *sg_out = sigmoidf_dev(logits[256]);
            __syncthreads();
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                for (int k = 0; k < 8; ++k)
                {
                    float bp = -INFINITY;
                    int bi = 0x7fffffff;
                    for (int j = 0; j < 8; ++j)
                    {
                        const int id = lane * 8 + j;
                        const float p = sp[id];
                        if (p > bp)
                        {
                            bp = p;
                            bi = id;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        if (op > bp || (op == bp && oi < bi))
                        {
                            bp = op;
                            bi = oi;
                        }
                    }
                    selw[k] = bp;
                    ids[k] = bi;
                    if (bi >= lane * 8 && bi < lane * 8 + 8)
                        sp[bi] = -INFINITY;
                    __syncwarp();
                }
                if (lane == 0)
                {
                    float sum = 0.0f;
                    for (int k = 0; k < 8; ++k)
                        sum += selw[k];
                    sum = fmaxf(sum, 6.103515625e-5f);
                    for (int k = 0; k < 8; ++k)
                    {
                        ids_out[k] = ids[k];
                        w_out[k] = selw[k] / sum;
                    }
                }
            }
        }

        __global__ void router_q8_gemv_topk_kernel(const int8_t *__restrict__ wq,
                                                   const uint16_t *__restrict__ wd,
                                                   const int8_t *__restrict__ xq,
                                                   const uint16_t *__restrict__ xd,
                                                   float *__restrict__ logits, int K, int N,
                                                   int32_t *__restrict__ ids_out,
                                                   float *__restrict__ w_out,
                                                   float *__restrict__ sg_out,
                                                   int32_t *__restrict__ counter)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row < N)
            {
                const int chunks = K >> 5;
                const int8_t *wrow = wq + static_cast<size_t>(row) * K;
                const uint16_t *drow = wd + static_cast<size_t>(row) * chunks;
                float acc = 0.0f;
                for (int c = lane; c < chunks; c += 32)
                {
                    const int off = c * 32;
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
                    const uint4 a0 = *reinterpret_cast<const uint4 *>(xq + off);
                    const uint4 a1 = *reinterpret_cast<const uint4 *>(xq + off + 16);
                    int dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
                    dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
                    dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
                    dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
                    dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
                    dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
                    dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
                    dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
                    const float dw = half_bits_to_float(drow[c]);
                    const float dx = half_bits_to_float(xd[c]);
                    acc = fmaf(static_cast<float>(dot), dw * dx, acc);
                }
                acc = warp_sum(acc);
                if (lane == 0)
                    logits[row] = acc;
            }
            __threadfence();
            __syncthreads();
            __shared__ int is_last;
            if (tid == 0)
            {
                const int done = atomicAdd(counter, 1) + 1;
                is_last = (done == static_cast<int>(gridDim.x));
                if (is_last)
                    *counter = 0;
            }
            __syncthreads();
            if (!is_last)
                return;
            __shared__ float s_lg[256];
            s_lg[tid] = logits[tid];
            __syncthreads();
            if (tid == 0)
                *sg_out = sigmoidf_dev(logits[256]);
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                for (int k = 0; k < 8; ++k)
                {
                    float bp = -INFINITY;
                    int bi = 0x7fffffff;
                    for (int j = 0; j < 8; ++j)
                    {
                        const int id = lane * 8 + j;
                        const float p = s_lg[id];
                        if (p > bp)
                        {
                            bp = p;
                            bi = id;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        if (op > bp || (op == bp && oi < bi))
                        {
                            bp = op;
                            bi = oi;
                        }
                    }
                    selw[k] = bp;
                    ids[k] = bi;
                    if (bi >= lane * 8 && bi < lane * 8 + 8)
                        s_lg[bi] = -INFINITY;
                    __syncwarp();
                }
                float ex = 0.0f;
                if (lane < 8)
                    ex = expf(selw[lane] - selw[0]);
                float sum = ex;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off, 8);
                sum = __shfl_sync(0xffffffffu, sum, 0);
                if (lane < 8)
                {
                    ids_out[lane] = ids[lane];
                    w_out[lane] = ex / fmaxf(sum, 6.103515625e-5f);
                }
            }
        }

        __global__ void __launch_bounds__(128) router_q8_gemv_topk128_kernel(
            const int8_t *__restrict__ wq, const uint16_t *__restrict__ wd,
            const int8_t *__restrict__ xq, const uint16_t *__restrict__ xd,
            float *__restrict__ logits, int N, int32_t *__restrict__ ids_out,
            float *__restrict__ w_out, float *__restrict__ sg_out,
            int32_t *__restrict__ counter)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            if (row < N)
            {
                constexpr int K = 2048;
                constexpr int chunks = K >> 5;
                const int8_t *wrow = wq + static_cast<size_t>(row) * K;
                const uint16_t *drow = wd + static_cast<size_t>(row) * chunks;
                const int off0 = lane * 32;
                const int off1 = off0 + 32 * 32;
                const uint4 w00 = *reinterpret_cast<const uint4 *>(wrow + off0);
                const uint4 w01 = *reinterpret_cast<const uint4 *>(wrow + off0 + 16);
                const uint4 w10 = *reinterpret_cast<const uint4 *>(wrow + off1);
                const uint4 w11 = *reinterpret_cast<const uint4 *>(wrow + off1 + 16);
                const uint4 a00 = __ldg(reinterpret_cast<const uint4 *>(xq + off0));
                const uint4 a01 = __ldg(reinterpret_cast<const uint4 *>(xq + off0 + 16));
                const uint4 a10 = __ldg(reinterpret_cast<const uint4 *>(xq + off1));
                const uint4 a11 = __ldg(reinterpret_cast<const uint4 *>(xq + off1 + 16));
                int dot0 = __dp4a(static_cast<int>(w00.x), static_cast<int>(a00.x), 0);
                dot0 = __dp4a(static_cast<int>(w00.y), static_cast<int>(a00.y), dot0);
                dot0 = __dp4a(static_cast<int>(w00.z), static_cast<int>(a00.z), dot0);
                dot0 = __dp4a(static_cast<int>(w00.w), static_cast<int>(a00.w), dot0);
                dot0 = __dp4a(static_cast<int>(w01.x), static_cast<int>(a01.x), dot0);
                dot0 = __dp4a(static_cast<int>(w01.y), static_cast<int>(a01.y), dot0);
                dot0 = __dp4a(static_cast<int>(w01.z), static_cast<int>(a01.z), dot0);
                dot0 = __dp4a(static_cast<int>(w01.w), static_cast<int>(a01.w), dot0);
                const float dw0 = half_bits_to_float(drow[lane]);
                const float dx0 = half_bits_to_float(xd[lane]);
                float acc = static_cast<float>(dot0) * (dw0 * dx0);
                int dot1 = __dp4a(static_cast<int>(w10.x), static_cast<int>(a10.x), 0);
                dot1 = __dp4a(static_cast<int>(w10.y), static_cast<int>(a10.y), dot1);
                dot1 = __dp4a(static_cast<int>(w10.z), static_cast<int>(a10.z), dot1);
                dot1 = __dp4a(static_cast<int>(w10.w), static_cast<int>(a10.w), dot1);
                dot1 = __dp4a(static_cast<int>(w11.x), static_cast<int>(a11.x), dot1);
                dot1 = __dp4a(static_cast<int>(w11.y), static_cast<int>(a11.y), dot1);
                dot1 = __dp4a(static_cast<int>(w11.z), static_cast<int>(a11.z), dot1);
                dot1 = __dp4a(static_cast<int>(w11.w), static_cast<int>(a11.w), dot1);
                const float dw1 = half_bits_to_float(drow[lane + 32]);
                const float dx1 = half_bits_to_float(xd[lane + 32]);
                acc = fmaf(static_cast<float>(dot1), dw1 * dx1, acc);
                acc = warp_sum(acc);
                if (lane == 0)
                    logits[row] = acc;
            }
            __threadfence();
            __syncthreads();
            __shared__ int is_last;
            if (tid == 0)
            {
                const int done = atomicAdd(counter, 1) + 1;
                is_last = (done == static_cast<int>(gridDim.x));
                if (is_last)
                    *counter = 0;
            }
            __syncthreads();
            if (!is_last)
                return;
            __shared__ float s_lg[256];
            s_lg[tid] = logits[tid];
            s_lg[tid + 128] = logits[tid + 128];
            __syncthreads();
            if (tid == 0)
                *sg_out = sigmoidf_dev(logits[256]);
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                for (int k = 0; k < 8; ++k)
                {
                    float bp = -INFINITY;
                    int bi = 0x7fffffff;
                    for (int j = 0; j < 8; ++j)
                    {
                        const int id = lane * 8 + j;
                        const float p = s_lg[id];
                        if (p > bp)
                        {
                            bp = p;
                            bi = id;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        if (op > bp || (op == bp && oi < bi))
                        {
                            bp = op;
                            bi = oi;
                        }
                    }
                    selw[k] = bp;
                    ids[k] = bi;
                    if (bi >= lane * 8 && bi < lane * 8 + 8)
                        s_lg[bi] = -INFINITY;
                    __syncwarp();
                }
                float ex = 0.0f;
                if (lane < 8)
                    ex = expf(selw[lane] - selw[0]);
                float sum = ex;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off, 8);
                sum = __shfl_sync(0xffffffffu, sum, 0);
                if (lane < 8)
                {
                    ids_out[lane] = ids[lane];
                    w_out[lane] = ex / fmaxf(sum, 6.103515625e-5f);
                }
            }
        }

        // ---------------- Router + shared gate ----------------
        // logits[256] is the router GEMV output. One block, 256 threads.
        __global__ void router_topk_kernel(const float *__restrict__ logits,
                                           int32_t *__restrict__ ids_out,
                                           float *__restrict__ w_out,
                                           float *__restrict__ sg_out)
        {
            __shared__ float sp[256];
            __shared__ float red[8];
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float lg = logits[tid];
            // softmax over all 256 logits using warp + shared reduction
            float mx = warp_max(lg);
            if (lane == 0)
                red[warp] = mx;
            __syncthreads();
            if (tid == 0)
            {
                float m = red[0];
                for (int i = 1; i < 8; ++i)
                    m = fmaxf(m, red[i]);
                red[0] = m;
            }
            __syncthreads();
            const float m = red[0];
            const float ex = expf(lg - m);
            float sm = warp_sum(ex);
            if (lane == 0)
                red[warp] = sm;
            __syncthreads();
            if (tid == 0)
            {
                float s = 0.0f;
                for (int i = 0; i < 8; ++i)
                    s += red[i];
                red[0] = s;
            }
            __syncthreads();
            sp[tid] = ex / red[0];
            if (tid == 0)
                *sg_out = sigmoidf_dev(logits[256]);
            __syncthreads();
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                for (int k = 0; k < 8; ++k)
                {
                    float bp = -INFINITY;
                    int bi = 0x7fffffff;
                    for (int j = 0; j < 8; ++j)
                    {
                        const int id = lane * 8 + j;
                        const float p = sp[id];
                        if (p > bp)
                        {
                            bp = p;
                            bi = id;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        if (op > bp || (op == bp && oi < bi))
                        {
                            bp = op;
                            bi = oi;
                        }
                    }
                    selw[k] = bp;
                    ids[k] = bi;
                    if (bi >= lane * 8 && bi < lane * 8 + 8)
                        sp[bi] = -INFINITY;
                    __syncwarp();
                }
                if (lane == 0)
                {
                    float sum = 0.0f;
                    for (int k = 0; k < 8; ++k)
                        sum += selw[k];
                    sum = fmaxf(sum, 6.103515625e-5f);
                    for (int k = 0; k < 8; ++k)
                    {
                        ids_out[k] = ids[k];
                        w_out[k] = selw[k] / sum;
                    }
                }
            }
        }

        __global__ void __launch_bounds__(256) router_gemm_tiled_kernel(
            const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ logits,
            int K, int N, int T)
        {
            const int bn = static_cast<int>(blockIdx.x) * 64;
            const int bm = static_cast<int>(blockIdx.y) * 32;
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid & 15;
            const int ty = tid >> 4;
            __shared__ float sX[32][33];
            __shared__ float sW[64][33];
            float acc[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += 32)
            {
                const int r = tid >> 3;
                const int c4 = tid & 7;
                if (r < 32 && bm + r < T)
                {
                    const float4 xv = *reinterpret_cast<const float4 *>(
                        x + static_cast<size_t>(bm + r) * K + k0 + c4 * 4);
                    sX[r][c4 * 4 + 0] = xv.x;
                    sX[r][c4 * 4 + 1] = xv.y;
                    sX[r][c4 * 4 + 2] = xv.z;
                    sX[r][c4 * 4 + 3] = xv.w;
                }
                else if (r < 32)
                {
                    sX[r][c4 * 4 + 0] = 0.0f;
                    sX[r][c4 * 4 + 1] = 0.0f;
                    sX[r][c4 * 4 + 2] = 0.0f;
                    sX[r][c4 * 4 + 3] = 0.0f;
                }
                for (int idx = tid; idx < 64 * 8; idx += 256)
                {
                    const int wr = idx >> 3;
                    const int wc = idx & 7;
                    if (bn + wr < N)
                    {
                        const float4 wv = *reinterpret_cast<const float4 *>(
                            w + static_cast<size_t>(bn + wr) * K + k0 + wc * 4);
                        sW[wr][wc * 4 + 0] = wv.x;
                        sW[wr][wc * 4 + 1] = wv.y;
                        sW[wr][wc * 4 + 2] = wv.z;
                        sW[wr][wc * 4 + 3] = wv.w;
                    }
                    else
                    {
                        sW[wr][wc * 4 + 0] = 0.0f;
                        sW[wr][wc * 4 + 1] = 0.0f;
                        sW[wr][wc * 4 + 2] = 0.0f;
                        sW[wr][wc * 4 + 3] = 0.0f;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 32; ++k)
                {
                    const float a0 = sX[ty * 2 + 0][k];
                    const float a1 = sX[ty * 2 + 1][k];
                    const float b0 = sW[tx * 4 + 0][k];
                    const float b1 = sW[tx * 4 + 1][k];
                    const float b2 = sW[tx * 4 + 2][k];
                    const float b3 = sW[tx * 4 + 3][k];
                    acc[0][0] = fmaf(a0, b0, acc[0][0]);
                    acc[0][1] = fmaf(a0, b1, acc[0][1]);
                    acc[0][2] = fmaf(a0, b2, acc[0][2]);
                    acc[0][3] = fmaf(a0, b3, acc[0][3]);
                    acc[1][0] = fmaf(a1, b0, acc[1][0]);
                    acc[1][1] = fmaf(a1, b1, acc[1][1]);
                    acc[1][2] = fmaf(a1, b2, acc[1][2]);
                    acc[1][3] = fmaf(a1, b3, acc[1][3]);
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                const int t = bm + ty * 2 + i;
                if (t >= T)
                    continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = bn + tx * 4 + j;
                    if (n < N)
                        logits[static_cast<size_t>(t) * N + n] = acc[i][j];
                }
            }
        }

        __global__ void router_gemv_batch_kernel(const float *__restrict__ w,
                                                 const float *__restrict__ x,
                                                 float *__restrict__ logits, int K, int N, int T)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;
            const int tbase = static_cast<int>(blockIdx.y) * kBatchB;
            const int tcnt = min(kBatchB, T - tbase);
            if (tcnt <= 0)
                return;
            const float *wrow = w + static_cast<size_t>(row) * K;
            float acc[kBatchB];
#pragma unroll
            for (int t = 0; t < kBatchB; ++t)
                acc[t] = 0.0f;
            for (int k = lane * 4; k < K; k += 128)
            {
                const float4 wv = *reinterpret_cast<const float4 *>(wrow + k);
                for (int t = 0; t < kBatchB; ++t)
                {
                    if (t < tcnt)
                    {
                        const float4 xv = *reinterpret_cast<const float4 *>(
                            x + static_cast<size_t>(tbase + t) * K + k);
                        acc[t] = fmaf(wv.x, xv.x, acc[t]);
                        acc[t] = fmaf(wv.y, xv.y, acc[t]);
                        acc[t] = fmaf(wv.z, xv.z, acc[t]);
                        acc[t] = fmaf(wv.w, xv.w, acc[t]);
                    }
                }
            }
            for (int t = 0; t < kBatchB; ++t)
            {
                if (t < tcnt)
                {
                    float v = acc[t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0)
                        logits[static_cast<size_t>(tbase + t) * N + row] = v;
                }
            }
        }

        __global__ void router_topk_batch_kernel(const float *__restrict__ logits,
                                                 int32_t *__restrict__ ids_out,
                                                 float *__restrict__ w_out,
                                                 float *__restrict__ sg_out, int T)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            __shared__ float sp[256];
            __shared__ float red[8];
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *lgp = logits + static_cast<size_t>(t) * (kExperts + 1);
            const float lg = lgp[tid];
            float mx = warp_max(lg);
            if (lane == 0)
                red[warp] = mx;
            __syncthreads();
            if (tid == 0)
            {
                float m = red[0];
                for (int i = 1; i < 8; ++i)
                    m = fmaxf(m, red[i]);
                red[0] = m;
            }
            __syncthreads();
            const float m = red[0];
            const float ex = expf(lg - m);
            float sm = warp_sum(ex);
            if (lane == 0)
                red[warp] = sm;
            __syncthreads();
            if (tid == 0)
            {
                float sum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    sum += red[i];
                red[0] = sum;
            }
            __syncthreads();
            sp[tid] = ex / red[0];
            if (tid == 0)
                sg_out[t] = sigmoidf_dev(lgp[256]);
            __syncthreads();
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                for (int k = 0; k < 8; ++k)
                {
                    float bp = -INFINITY;
                    int bi = 0x7fffffff;
                    for (int j = 0; j < 8; ++j)
                    {
                        const int id = lane * 8 + j;
                        const float p = sp[id];
                        if (p > bp)
                        {
                            bp = p;
                            bi = id;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        if (op > bp || (op == bp && oi < bi))
                        {
                            bp = op;
                            bi = oi;
                        }
                    }
                    selw[k] = bp;
                    ids[k] = bi;
                    if (bi >= lane * 8 && bi < lane * 8 + 8)
                        sp[bi] = -INFINITY;
                    __syncwarp();
                }
                if (lane == 0)
                {
                    float sum = 0.0f;
                    for (int k = 0; k < 8; ++k)
                        sum += selw[k];
                    sum = fmaxf(sum, 6.103515625e-5f);
                    for (int k = 0; k < 8; ++k)
                    {
                        ids_out[t * 8 + k] = ids[k];
                        w_out[t * 8 + k] = selw[k] / sum;
                    }
                }
            }
        }

    } // namespace

    void router_gemv_topk(const float *w, const float *x, float *logits, int K, int N,
                          int32_t *ids_out, float *w_out, float *sg_out, int32_t *counter,
                          int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 4) != 0 || N != kExperts + 1)
            throw std::invalid_argument("router_gemv_topk: invalid shape");
        DeviceGuard guard(device, "router_gemv_topk");
        const unsigned grid = static_cast<unsigned>((N + 7) / 8);
        router_gemv_topk_kernel<<<grid, 256, 0, stream>>>(w, x, logits, K, N, ids_out, w_out,
                                                         sg_out, counter);
        QWEN4_CHECK(cudaGetLastError(), "router_gemv_topk launch", device);
    }

    void router_q8_gemv_topk(const Q8Packed &w, const int8_t *xq, const uint16_t *xd,
                             float *logits, int32_t *ids_out, float *w_out, float *sg_out,
                             int32_t *counter, int device, cudaStream_t stream)
    {
        if (w.K <= 0 || (w.K % 32) != 0 || w.N <= 0 || w.q == nullptr)
            throw std::invalid_argument("router_q8_gemv_topk: invalid shape");
        DeviceGuard guard(device, "router_q8_gemv_topk");
        if (w.K == 2048 && w.N == kExperts + 1)
        {
            const unsigned grid = static_cast<unsigned>((w.N + 3) / 4);
            router_q8_gemv_topk128_kernel<<<grid, 128, 0, stream>>>(
                w.q, w.d, xq, xd, logits, w.N, ids_out, w_out, sg_out, counter);
        }
        else
        {
            const unsigned grid = static_cast<unsigned>((w.N + 7) / 8);
            router_q8_gemv_topk_kernel<<<grid, 256, 0, stream>>>(
                w.q, w.d, xq, xd, logits, w.K, w.N, ids_out, w_out, sg_out, counter);
        }
        QWEN4_CHECK(cudaGetLastError(), "router_q8_gemv_topk launch", device);
    }

    void router_topk(const float *logits, const float *x, const float *gate_shexp_w,
                     int32_t *ids_out, float *w_out, float *sg_out, int device,
                     cudaStream_t stream)
    {
        (void)x; (void)gate_shexp_w;
        DeviceGuard guard(device, "router_topk");
        router_topk_kernel<<<1, 256, 0, stream>>>(logits, ids_out, w_out, sg_out);
        QWEN4_CHECK(cudaGetLastError(), "router_topk launch", device);
    }

    void router_gemv_batch(const float *w, const float *x, float *logits, int K, int N, int T,
                           int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 4) != 0 || N != kExperts + 1 || T <= 0)
            throw std::invalid_argument("router_gemv_batch: invalid shape");
        DeviceGuard guard(device, "router_gemv_batch");
        if (T >= 32 && (K % 32) == 0)
        {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64),
                            static_cast<unsigned>((T + 31) / 32));
            router_gemm_tiled_kernel<<<grid, 256, 0, stream>>>(w, x, logits, K, N, T);
        }
        else
        {
            const dim3 grid(static_cast<unsigned>((N + 7) / 8),
                            static_cast<unsigned>((T + kBatchB - 1) / kBatchB));
            router_gemv_batch_kernel<<<grid, 256, 0, stream>>>(w, x, logits, K, N, T);
        }
        QWEN4_CHECK(cudaGetLastError(), "router_gemv_batch launch", device);
    }

    void router_topk_batch(const float *logits, int32_t *ids_out, float *w_out, float *sg_out,
                           int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "router_topk_batch");
        router_topk_batch_kernel<<<T, 256, 0, stream>>>(logits, ids_out, w_out, sg_out, T);
        QWEN4_CHECK(cudaGetLastError(), "router_topk_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
