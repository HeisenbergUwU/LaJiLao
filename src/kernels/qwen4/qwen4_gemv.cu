// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // Fused silu(pre/4) + quantize + packed Q8_0 GEMV (K=256).
        __global__ void gemv_q8_0_up_silu_kernel(const int8_t *__restrict__ wq,
                                                 const uint16_t *__restrict__ wd,
                                                 const float *__restrict__ pre,
                                                 float *__restrict__ y, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ alignas(16) int8_t sq[256];
            __shared__ alignas(16) uint16_t sd[8];
            const float z = pre[warp * 32 + lane] * 0.25f;
            const float v = z * sigmoidf_dev(z);
            write_split_block_from_warp(v, lane, sq + warp * 32, sd + warp);
            __syncthreads();
            // 8 lanes per row, 4 rows per warp, 32B/lane (one full 32-value block).
            const int sub = lane >> 3;
            const int lane8 = lane & 7;
            const int row = static_cast<int>(blockIdx.x) * 32 + warp * 4 + sub;
            const bool valid = row < N;
            const int r = valid ? row : 0;
            const int8_t *wrow = wq + static_cast<size_t>(r) * 256;
            const uint16_t *drow = wd + static_cast<size_t>(r) * 8;
            const int off = lane8 * 32;
            const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(sq + off);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(sq + off + 16);
            int dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
            dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
            dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
            dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
            dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
            dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
            dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
            dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
            float acc = static_cast<float>(dot) * half_bits_to_float(drow[lane8]) *
                        half_bits_to_float(sd[lane8]);
#pragma unroll
            for (int d = 4; d > 0; d >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, d, 8);
            if (valid && lane8 == 0)
                y[row] = acc;
#else
            (void)wq; (void)wd; (void)pre; (void)y; (void)N;
#endif
        }

        // Fused HC up GEMV (K=256, N=4*dim) + gate sigmoid + stream mean + split Q8 + Q8_1.
        // grid = dim/32 blocks, block = 1024 threads (128 rows x 8 lanes).
        __global__ void __launch_bounds__(1024) gemv_q8_0_up_finalize_kernel(
            const int8_t *__restrict__ wq, const uint16_t *__restrict__ wd,
            const float *__restrict__ pre, const float *__restrict__ xn,
            float *__restrict__ x_out, int8_t *__restrict__ xq, uint16_t *__restrict__ xd_out,
            Q81Block *__restrict__ xq81, int dim)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            __shared__ alignas(16) int8_t sq[256];
            __shared__ alignas(16) uint16_t sd[8];
            __shared__ float gate_s[128];
            if (tid < 256)
            {
                const int w = tid >> 5;
                const float z = pre[tid] * 0.25f;
                write_split_block_from_warp(z * sigmoidf_dev(z), lane, sq + w * 32, sd + w);
            }
            __syncthreads();
            const int row_id = tid >> 3;
            const int lane8 = tid & 7;
            const int c = row_id >> 5;
            const int dl = row_id & 31;
            const int d = static_cast<int>(blockIdx.x) * 32 + dl;
            const int row = c * dim + d;
            const int8_t *wrow = wq + static_cast<size_t>(row) * 256;
            const uint16_t *drow = wd + static_cast<size_t>(row) * 8;
            const int off = lane8 * 32;
            const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(sq + off);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(sq + off + 16);
            int dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
            dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
            dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
            dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
            dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
            dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
            dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
            dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
            float acc = static_cast<float>(dot) * half_bits_to_float(drow[lane8]) *
                        half_bits_to_float(sd[lane8]);
#pragma unroll
            for (int r = 4; r > 0; r >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, r, 8);
            if (lane8 == 0)
                gate_s[row_id] = acc;
            __syncthreads();
            if (tid < 32)
            {
                const int dd = static_cast<int>(blockIdx.x) * 32 + tid;
                float v = 0.0f;
#pragma unroll
                for (int cc = 0; cc < 4; ++cc)
                    v += xn[cc * dim + dd] * sigmoidf_dev(gate_s[cc * 32 + tid]);
                v *= 0.25f;
                x_out[dd] = v;
                write_split_block_from_warp(v, tid, xq + blockIdx.x * 32, xd_out + blockIdx.x);
                if (xq81 != nullptr)
                    write_q8_block_from_warp(v, tid, xq81 + blockIdx.x);
            }
#else
            (void)wq; (void)wd; (void)pre; (void)xn; (void)x_out; (void)xq; (void)xd_out;
            (void)xq81; (void)dim;
#endif
        }

        // Fused SwiGLU(gu[0..511], gu[512..1023]) + quantize + packed Q8_0 GEMV (K=512).
        __global__ void gemv_q8_0_shared_down_kernel(const int8_t *__restrict__ wq,
                                                     const uint16_t *__restrict__ wd,
                                                     const float *__restrict__ gu,
                                                     float *__restrict__ y, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ alignas(16) int8_t sq[512];
            __shared__ alignas(16) uint16_t sd[16];
            for (int b = warp; b < 16; b += 8)
            {
                const int i = b * 32 + lane;
                const float g = gu[i];
                const float u = gu[512 + i];
                const float v = (g * sigmoidf_dev(g)) * u;
                write_split_block_from_warp(v, lane, sq + b * 32, sd + b);
            }
            __syncthreads();
            // 16 lanes per row, 2 rows per warp, 32B/lane (one 32-value block).
            const int sub = lane >> 4;
            const int lane16 = lane & 15;
            const int row = static_cast<int>(blockIdx.x) * 16 + warp * 2 + sub;
            const bool valid = row < N;
            const int r = valid ? row : 0;
            const int8_t *wrow = wq + static_cast<size_t>(r) * 512;
            const uint16_t *drow = wd + static_cast<size_t>(r) * 16;
            const int off = lane16 * 32;
            const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(sq + off);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(sq + off + 16);
            int dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
            dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
            dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
            dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
            dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
            dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
            dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
            dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
            float acc = static_cast<float>(dot) * half_bits_to_float(drow[lane16]) *
                        half_bits_to_float(sd[lane16]);
#pragma unroll
            for (int d = 8; d > 0; d >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, d, 16);
            if (valid && lane16 == 0)
                y[row] = acc;
#else
            (void)wq; (void)wd; (void)gu; (void)y; (void)N;
#endif
        }

        // Packed Q8_0 x split-Q8 GEMV: 8 warps/block, one warp per row.
        // K >= 512: each lane reads 16 contiguous weight/act bytes per step
        // (two lanes share one 32-value block's scale); K == 256: 8 bytes/lane.
        template <int ChunkBytes, int KConst, bool Signal = false>
        __global__ void gemv_q8_0_packed_kernel(const int8_t *__restrict__ wq,
                                                const uint16_t *__restrict__ wd,
                                                const int8_t *__restrict__ xq,
                                                const uint16_t *__restrict__ xd,
                                                float *__restrict__ y, int N,
                                                int32_t *flag = nullptr,
                                                const int32_t *epoch = nullptr,
                                                int32_t *counter = nullptr)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int K = KConst;
            constexpr int kChunksPerBlock = 32 / ChunkBytes;
            constexpr int chunks = K / ChunkBytes;
            constexpr int blocks = K >> 5;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            const bool valid = row < N;
            if constexpr (!Signal)
            {
                if (!valid)
                    return;
            }
            const int8_t *wrow = wq + static_cast<size_t>(valid ? row : 0) * K;
            const uint16_t *drow = wd + static_cast<size_t>(valid ? row : 0) * blocks;
            float acc = 0.0f;
#pragma unroll
            for (int c0 = 0; c0 < chunks; c0 += 32)
            {
                const int c = c0 + lane;
                if (c < chunks)
                {
                    const int off = c * ChunkBytes;
                    int dot = 0;
                    if constexpr (ChunkBytes == 32)
                    {
                        const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
                        const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
                        const uint4 a0 = *reinterpret_cast<const uint4 *>(xq + off);
                        const uint4 a1 = *reinterpret_cast<const uint4 *>(xq + off + 16);
                        dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
                        dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
                        dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
                        dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
                        dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
                        dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
                        dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
                        dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
                    }
                    else if constexpr (ChunkBytes == 16)
                    {
                        const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + off);
                        const uint4 av = *reinterpret_cast<const uint4 *>(xq + off);
                        dot = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), 0);
                        dot = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), dot);
                        dot = __dp4a(static_cast<int>(wv.z), static_cast<int>(av.z), dot);
                        dot = __dp4a(static_cast<int>(wv.w), static_cast<int>(av.w), dot);
                    }
                    else
                    {
                        const uint2 wv = *reinterpret_cast<const uint2 *>(wrow + off);
                        const uint2 av = *reinterpret_cast<const uint2 *>(xq + off);
                        dot = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), 0);
                        dot = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), dot);
                    }
                    const int b = c / kChunksPerBlock;
                    const float dw = half_bits_to_float(drow[b]);
                    const float dx = half_bits_to_float(xd[b]);
                    acc = fmaf(static_cast<float>(dot), dw * dx, acc);
                }
            }
            acc = warp_sum(acc);
            if (valid && lane == 0)
                y[row] = acc;
            if constexpr (Signal)
            {
                if (valid && lane == 0)
                    __threadfence_system();
                __syncthreads();
                signal_grid_done(flag, epoch, counter);
            }
#else
            (void)wq; (void)wd; (void)xq; (void)xd; (void)y; (void)N;
            (void)flag; (void)epoch; (void)counter;
#endif
        }

        // Q4_K x split-Q8 GEMV (decode): 16 lanes/row split K halves across two 8-lane
        // sub-groups; block128 handles 8 rows.
        template <int KConst>
        __global__ void __launch_bounds__(128) gemv_q4k_packed_kernel(
            const uint8_t *__restrict__ w4, const int8_t *__restrict__ xq,
            const uint16_t *__restrict__ xd, float *__restrict__ y, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int K = KConst;
            constexpr int chunks = K / 256;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;
            const int half = (lane >> 3) & 1;
            const int base8 = lane & 24;
            const int rows_per_block = static_cast<int>(blockDim.x) >> 4;
            const int row = static_cast<int>(blockIdx.x) * rows_per_block + (tid >> 4);
            const bool valid = row < N;
            const int row_safe = valid ? row : 0;
            const uint8_t *wrow = w4 + static_cast<size_t>(row_safe) * chunks * 144u;
            float acc = 0.0f;
            for (int k = half; k < chunks; k += 2)
            {
                const uint4 *w = reinterpret_cast<const uint4 *>(wrow + static_cast<size_t>(k) * 144u);
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                if (sb == 0)
                    header = __ldg(w);
                const uint4 packed = __ldg(w + 1 + sb);
                const unsigned dm = __shfl_sync(0xffffffffu, header.x, base8);
                const int shift = 8 * (sb & 3);
                const unsigned a = __shfl_sync(0xffffffffu, header.y, base8) >> shift;
                const unsigned b = __shfl_sync(0xffffffffu, header.z, base8) >> shift;
                const unsigned c = __shfl_sync(0xffffffffu, header.w, base8) >> shift;
                const unsigned sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
                const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
                const float scale = d_w * static_cast<float>(sc);
                const float bias = -dmin * static_cast<float>(mn);
                const int src = base8 + (sb & 6);
                const int plane = 4 * (sb & 1);
                const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
                int q[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    q[i] = static_cast<int>(
                        (__shfl_sync(0xffffffffu, data[i], src) >> plane) & 0x0f0f0f0fu);
                    q[i + 4] = static_cast<int>(
                        (__shfl_sync(0xffffffffu, data[i], src + 1) >> plane) & 0x0f0f0f0fu);
                }
                const int blk = k * 8 + sb;
                const uint4 *ap = reinterpret_cast<const uint4 *>(xq + static_cast<size_t>(blk) * 32u);
                const uint4 a0 = __ldg(ap);
                const uint4 a1 = __ldg(ap + 1);
                int dot = __dp4a(q[0], static_cast<int>(a0.x), 0);
                dot = __dp4a(q[1], static_cast<int>(a0.y), dot);
                dot = __dp4a(q[2], static_cast<int>(a0.z), dot);
                dot = __dp4a(q[3], static_cast<int>(a0.w), dot);
                dot = __dp4a(q[4], static_cast<int>(a1.x), dot);
                dot = __dp4a(q[5], static_cast<int>(a1.y), dot);
                dot = __dp4a(q[6], static_cast<int>(a1.z), dot);
                dot = __dp4a(q[7], static_cast<int>(a1.w), dot);
                int dsum = __dp4a(0x01010101, static_cast<int>(a0.x), 0);
                dsum = __dp4a(0x01010101, static_cast<int>(a0.y), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a0.z), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a0.w), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a1.x), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a1.y), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a1.z), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a1.w), dsum);
                const float d8 = half_bits_to_float(xd[blk]);
                acc = fmaf(scale * d8, static_cast<float>(dot),
                           fmaf(bias, d8 * static_cast<float>(dsum), acc));
            }
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, delta, 8);
            const float other = __shfl_down_sync(0xffffffffu, acc, 8, 16);
            if (valid && sb == 0 && half == 0)
                y[row] = acc + other;
#else
            (void)w4; (void)xq; (void)xd; (void)y; (void)N;
#endif
        }

        __global__ void __launch_bounds__(1024) gemv_q4k_up_finalize_kernel(
            const uint8_t *__restrict__ w4, const float *__restrict__ pre,
            const float *__restrict__ xn, float *__restrict__ x_out,
            int8_t *__restrict__ xq, uint16_t *__restrict__ xd_out,
            Q81Block *__restrict__ xq81, int dim)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            __shared__ alignas(16) int8_t sq[256];
            __shared__ alignas(16) uint16_t sd[8];
            __shared__ float gate_s[128];
            if (tid < 256)
            {
                const int w = tid >> 5;
                const float z = pre[tid] * 0.25f;
                write_split_block_from_warp(z * sigmoidf_dev(z), lane, sq + w * 32, sd + w);
            }
            __syncthreads();
            const int row_id = tid >> 3;
            const int sb = tid & 7;
            const int c = row_id >> 5;
            const int dl = row_id & 31;
            const int d = static_cast<int>(blockIdx.x) * 32 + dl;
            const int row = c * dim + d;
            const uint8_t *blk = w4 + static_cast<size_t>(row) * 144u;
            const float d8 = half_bits_to_float(sd[sb]);
            const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb, sq + sb * 32, d8);
            float acc = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                             qd.bias * d8 * static_cast<float>(qd.dsum));
#pragma unroll
            for (int r = 4; r > 0; r >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, r, 8);
            if (sb == 0)
                gate_s[row_id] = acc;
            __syncthreads();
            if (tid < 32)
            {
                const int dd = static_cast<int>(blockIdx.x) * 32 + tid;
                float v = 0.0f;
#pragma unroll
                for (int cc = 0; cc < 4; ++cc)
                    v += xn[cc * dim + dd] * sigmoidf_dev(gate_s[cc * 32 + tid]);
                v *= 0.25f;
                x_out[dd] = v;
                write_split_block_from_warp(v, tid, xq + blockIdx.x * 32, xd_out + blockIdx.x);
                if (xq81 != nullptr)
                    write_q8_block_from_warp(v, tid, xq81 + blockIdx.x);
            }
#else
            (void)w4; (void)pre; (void)xn; (void)x_out; (void)xq; (void)xd_out; (void)xq81;
            (void)dim;
#endif
        }

        __global__ void __launch_bounds__(1024) gemv_q4k_shared_down_kernel(
            const uint8_t *__restrict__ w4, const float *__restrict__ gu,
            float *__restrict__ y, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ alignas(16) int8_t sq[512];
            __shared__ alignas(16) uint16_t sd[16];
            if (warp < 16)
            {
                const int i = warp * 32 + lane;
                const float g = gu[i];
                const float u = gu[512 + i];
                const float v = (g * sigmoidf_dev(g)) * u;
                write_split_block_from_warp(v, lane, sq + warp * 32, sd + warp);
            }
            __syncthreads();
            const int sb = lane & 7;
            const int half = (lane >> 3) & 1;
            const int row = static_cast<int>(blockIdx.x) * 64 + (tid >> 4);
            if (row >= N)
                return;
            const uint8_t *blk = w4 + static_cast<size_t>(row) * 288u + half * 144u;
            const int b8 = half * 8 + sb;
            const int8_t *act = sq + b8 * 32;
            const float d8 = half_bits_to_float(sd[b8]);
            const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb, act, d8);
            float acc = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                             qd.bias * d8 * static_cast<float>(qd.dsum));
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, delta, 8);
            const float other = __shfl_down_sync(0xffffffffu, acc, 8, 16);
            if ((lane & 15) == 0)
                y[row] = acc + other;
#else
            (void)w4; (void)gu; (void)y; (void)N;
#endif
        }

        template <int KConst>
        __global__ void __launch_bounds__(128) gemv_q4k_packed_g4_kernel(
            const uint8_t *__restrict__ w4, const int8_t *__restrict__ xq,
            const uint16_t *__restrict__ xd, float *__restrict__ y, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int K = KConst;
            constexpr int chunks = K / 256;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int sb = lane & 7;
            const int g = (lane >> 3) & 3;
            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            const bool valid = row < N;
            const int row_safe = valid ? row : 0;
            const uint8_t *wrow = w4 + static_cast<size_t>(row_safe) * chunks * 144u;
            float acc = 0.0f;
            for (int k = g; k < chunks; k += 4)
            {
                const uint8_t *blk = wrow + static_cast<size_t>(k) * 144u;
                const int b8 = k * 8 + sb;
                const int8_t *act = xq + static_cast<size_t>(b8) * 32u;
                const float d8 = half_bits_to_float(xd[b8]);
                const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb, act, d8);
                acc = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                           fmaf(qd.bias, d8 * static_cast<float>(qd.dsum), acc));
            }
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, delta, 8);
            const float p1 = __shfl_down_sync(0xffffffffu, acc, 8, 32);
            const float p2 = __shfl_down_sync(0xffffffffu, acc, 16, 32);
            const float p3 = __shfl_down_sync(0xffffffffu, acc, 24, 32);
            if (valid && lane == 0)
                y[row] = acc + p1 + p2 + p3;
#else
            (void)w4; (void)xq; (void)xd; (void)y; (void)N;
#endif
        }

        // ---------------- Q5_K x Q8_1 GEMV ----------------
        // 128 threads/block = 16 rows/block, 8 lanes/row (like q4k_dp4a).
        __global__ void __launch_bounds__(128) gemv_q5k_q8_1_kernel(
            const uint4 *__restrict__ weights, const int *__restrict__ xq, float *__restrict__ y,
            int chunks, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kRowsPerBlock = 16;
            constexpr int kWordsPerChunk = 72;
            constexpr unsigned kFullMask = 0xffffffffu;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;
            const int first = lane & 24;
            const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid >> 3);
            const bool valid = row < N;
            const uint4 *w = weights + static_cast<size_t>(valid ? row : 0) *
                                         static_cast<size_t>(chunks) * 11u;
            __shared__ int tile[2][kWordsPerChunk];
            float sum = 0.0f;
            for (int k = 0; k < chunks; ++k)
            {
                const int slot = k & 1;
                if (tid < kWordsPerChunk)
                    tile[slot][tid] = __ldg(xq + k * kWordsPerChunk + tid);
                uint4 header = make_uint4(0, 0, 0, 0);
                uint4 qh0 = make_uint4(0, 0, 0, 0), qh1 = make_uint4(0, 0, 0, 0);
                uint4 packed = make_uint4(0, 0, 0, 0);
                if (valid && lane == first)
                    header = __ldg(w);
                if (valid)
                {
                    qh0 = __ldg(w + 1);
                    qh1 = __ldg(w + 2);
                    packed = __ldg(w + 3 + sb);
                }
                w += 11;
                const unsigned dm = __shfl_sync(kFullMask, header.x, first);
                const int shift = 8 * (sb & 3);
                const unsigned a = __shfl_sync(kFullMask, header.y, first) >> shift;
                const unsigned b = __shfl_sync(kFullMask, header.z, first) >> shift;
                const unsigned c = __shfl_sync(kFullMask, header.w, first) >> shift;
                const unsigned sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
                const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
                const float scale = d_w * static_cast<float>(sc);
                const float bias = -dmin * static_cast<float>(mn);

                const int src = first + (sb & 6);
                const int plane = 4 * (sb & 1);
                const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
                int q[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    q[i] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src) >> plane) & 0x0f0f0f0fu);
                    q[i + 4] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src + 1) >> plane) & 0x0f0f0f0fu);
                }
                const unsigned qhw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const unsigned high = ((qhw[i] >> sb) & 0x01010101u) << 4;
                    q[i] = static_cast<int>(static_cast<unsigned>(q[i]) | high);
                }
                __syncthreads();
                const int *act = &tile[slot][sb * 9];
                const unsigned ds = static_cast<unsigned>(act[0]);
                const float d8 = half_bits_to_float(static_cast<uint16_t>(ds & 0xffffu));
                int dot = 0;
                int dot_sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int av = act[i + 1];
                    dot = __dp4a(q[i], av, dot);
                    dot_sum = __dp4a(0x01010101, av, dot_sum);
                }
                const float s8 = d8 * static_cast<float>(dot_sum);
                sum = fmaf(scale * d8, static_cast<float>(dot), fmaf(bias, s8, sum));
            }
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                sum += __shfl_down_sync(kFullMask, sum, delta, 8);
            if (sb == 0 && valid)
                y[row] = sum;
#else
            (void)weights; (void)xq; (void)y; (void)chunks; (void)N;
#endif
        }

        // ---------------- F32 / BF16 GEMV ----------------
        __global__ void gemv_f32_kernel(const float *__restrict__ w, const float *__restrict__ x,
                                        float *__restrict__ y, int K, int N)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            if (row >= N)
                return;
            const float *wrow = w + static_cast<size_t>(row) * K;
            float acc = 0.0f;
            for (int k = lane; k < K; k += 32)
                acc = fmaf(wrow[k], x[k], acc);
            acc = warp_sum(acc);
            if (lane == 0)
                y[row] = acc;
        }

        // Q6_K weights with 224-byte aligned-padded blocks (row stride nb*224).
        template <int Tokens>
        __global__ void gemv_q6k_padded_rows_kernel(const uint8_t *__restrict__ w,
                                                    const Q81Block *__restrict__ xq8,
                                                    float *__restrict__ y, int n, int nb, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                                     static_cast<int>(threadIdx.x)) >> 5;
            if (warp_global >= n)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int lane_grp = lane >> 3;
            const int seg = lane & 7;
            const int h = seg >> 2;
            const int t = seg & 3;
            const int ql_seg_off = h * 64 + ((t & 1) ? 32 : 0);
            const int qh_seg_off = 128 + h * 32;
            const int nib_shift = (t >= 2) ? 4 : 0;
            const int hi_shift = 2 * t;
            const uint8_t *row = w + static_cast<size_t>(warp_global) *
                                         static_cast<size_t>(nb) * 224u;
            const int sub32 = static_cast<int>(0xE0E0E0E0u);
            const size_t token_stride = static_cast<size_t>(nb) * 8u;
            float acc[Tokens];
#pragma unroll
            for (int ti = 0; ti < Tokens; ++ti)
                acc[ti] = 0.0f;
            for (int kb = lane_grp; kb < nb; kb += 4)
            {
                const uint8_t *blk = row + static_cast<size_t>(kb) * 224u;
                const float d = half_bits_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
                const int sc0 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t]));
                const int sc1 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t + 1]));
                const uint4 qla = __ldg(reinterpret_cast<const uint4 *>(blk + ql_seg_off));
                const uint4 qlb = __ldg(reinterpret_cast<const uint4 *>(blk + ql_seg_off + 16));
                const uint4 qha = __ldg(reinterpret_cast<const uint4 *>(blk + qh_seg_off));
                const uint4 qhb = __ldg(reinterpret_cast<const uint4 *>(blk + qh_seg_off + 16));
                const unsigned qlw[8] = {qla.x, qla.y, qla.z, qla.w,
                                         qlb.x, qlb.y, qlb.z, qlb.w};
                const unsigned qhw[8] = {qha.x, qha.y, qha.z, qha.w,
                                         qhb.x, qhb.y, qhb.z, qhb.w};
                int packed[8];
#pragma unroll
                for (int wi = 0; wi < 8; ++wi)
                {
                    packed[wi] = static_cast<int>(((qlw[wi] >> nib_shift) & 0x0F0F0F0Fu) |
                                                  (((qhw[wi] >> hi_shift) & 0x03030303u) << 4));
                }
                const Q81Block *qbase = xq8 + static_cast<size_t>(kb) * 8 + seg;
#pragma unroll
                for (int ti = 0; ti < Tokens; ++ti)
                {
                    if (ti < T)
                    {
                        const Q81Block *q8 = qbase + static_cast<size_t>(ti) * token_stride;
                        const float d8 = half_bits_to_float(q8->d);
                        const int *u = reinterpret_cast<const int *>(q8->qs);
                        int sumi0 = 0, sumi1 = 0;
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int uv = u[wi];
                            sumi0 = __dp4a(packed[wi], uv, sumi0);
                            sumi0 = __dp4a(sub32, uv, sumi0);
                        }
#pragma unroll
                        for (int wi = 4; wi < 8; ++wi)
                        {
                            const int uv = u[wi];
                            sumi1 = __dp4a(packed[wi], uv, sumi1);
                            sumi1 = __dp4a(sub32, uv, sumi1);
                        }
                        const float combined = static_cast<float>(sc0) * static_cast<float>(sumi0) +
                                               static_cast<float>(sc1) * static_cast<float>(sumi1);
                        acc[ti] += d * d8 * combined;
                    }
                }
            }
#pragma unroll
            for (int ti = 0; ti < Tokens; ++ti)
            {
                const float sum = warp_sum(acc[ti]);
                if (lane == 0 && ti < T)
                    y[static_cast<size_t>(ti) * static_cast<size_t>(n) +
                      static_cast<size_t>(warp_global)] = sum;
            }
#else
            (void)w; (void)xq8; (void)y; (void)n; (void)nb; (void)T;
#endif
        }

        __global__ void gemv_bf16_kernel(const uint16_t *__restrict__ w,
                                         const float *__restrict__ x, float *__restrict__ y,
                                         int K, int N)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            if (row >= N)
                return;
            const uint16_t *wrow = w + static_cast<size_t>(row) * K;
            float acc = 0.0f;
            for (int k = lane; k < K; k += 32)
                acc = fmaf(bf16_bits_to_float(wrow[k]), x[k], acc);
            acc = warp_sum(acc);
            if (lane == 0)
                y[row] = acc;
        }

        __global__ void __launch_bounds__(128) gemm_bf16_pair_decode_kernel(
            const uint16_t *__restrict__ wq, const uint16_t *__restrict__ wk,
            const float *__restrict__ x, float *__restrict__ yq, float *__restrict__ yk,
            int K, int Nq, int Nk)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            if (row >= Nq + Nk)
                return;
            const bool is_q = row < Nq;
            const uint16_t *wrow =
                is_q ? wq + static_cast<size_t>(row) * K
                     : wk + static_cast<size_t>(row - Nq) * K;
            float acc = 0.0f;
            for (int k = lane * 8; k < K; k += 256)
            {
                const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wrow + k));
                const float4 a = *reinterpret_cast<const float4 *>(x + k);
                const float4 b = *reinterpret_cast<const float4 *>(x + k + 4);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.x & 0xffffu)), a.x, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.x >> 16)), a.y, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.y & 0xffffu)), a.z, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.y >> 16)), a.w, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.z & 0xffffu)), b.x, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.z >> 16)), b.y, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.w & 0xffffu)), b.z, acc);
                acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(wv.w >> 16)), b.w, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0)
            {
                if (is_q)
                    yq[row] = acc;
                else
                    yk[row - Nq] = acc;
            }
#else
            (void)wq; (void)wk; (void)x; (void)yq; (void)yk; (void)K; (void)Nq; (void)Nk;
#endif
        }

    } // namespace

    void gemv_q8_0_up_silu(const Q8Packed &w, const float *pre, float *y, int device,
                           cudaStream_t stream)
    {
        if (w.K != 256 || w.N <= 0)
            throw std::invalid_argument("gemv_q8_0_up_silu: expects K=256");
        DeviceGuard guard(device, "gemv_q8_0_up_silu");
        gemv_q8_0_up_silu_kernel<<<(w.N + 31) / 32, 256, 0, stream>>>(w.q, w.d, pre, y, w.N);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_up_silu launch", device);
    }

    void hc_up_finalize(const Q8Packed &w, const float *pre, const float *xn, float *x_out,
                        int8_t *xq, uint16_t *xd_out, Q81 *xq81, int dim, int device,
                        cudaStream_t stream)
    {
        if (w.K != 256 || dim <= 0 || (dim % 32) != 0 || w.N != 4 * dim)
            throw std::invalid_argument("hc_up_finalize: invalid shape");
        DeviceGuard guard(device, "hc_up_finalize");
        if (w.q4 != nullptr)
            gemv_q4k_up_finalize_kernel<<<dim / 32, 1024, 0, stream>>>(
                w.q4, pre, xn, x_out, xq, xd_out, xq81, dim);
        else
            gemv_q8_0_up_finalize_kernel<<<dim / 32, 1024, 0, stream>>>(
                w.q, w.d, pre, xn, x_out, xq, xd_out, xq81, dim);
        QWEN4_CHECK(cudaGetLastError(), "hc_up_finalize launch", device);
    }

    void gemv_q8_0_shared_down(const Q8Packed &w, const float *gu, float *y, int device,
                               cudaStream_t stream)
    {
        if (w.K != 512 || w.N <= 0)
            throw std::invalid_argument("gemv_q8_0_shared_down: expects K=512");
        DeviceGuard guard(device, "gemv_q8_0_shared_down");
        if (w.q4 != nullptr)
            gemv_q4k_shared_down_kernel<<<(w.N + 63) / 64, 1024, 0, stream>>>(w.q4, gu, y, w.N);
        else
            gemv_q8_0_shared_down_kernel<<<(w.N + 15) / 16, 256, 0, stream>>>(w.q, w.d, gu, y,
                                                                             w.N);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_shared_down launch", device);
    }

    void gemv_q8_0_signal(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y,
                          int32_t *flag, const int32_t *epoch, int32_t *counter, int device,
                          cudaStream_t stream)
    {
        if (w.K != 2048 || w.N <= 0)
            throw std::invalid_argument("gemv_q8_0_signal: expects K=2048");
        DeviceGuard guard(device, "gemv_q8_0_signal");
        const unsigned grid = static_cast<unsigned>((w.N + 7) / 8);
        gemv_q8_0_packed_kernel<32, 2048, true><<<grid, 256, 0, stream>>>(
            w.q, w.d, xq, xd, y, w.N, flag, epoch, counter);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_signal launch", device);
    }

    void gemv_q8_0(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y, int device,
                   cudaStream_t stream)
    {
        if (w.K <= 0 || (w.K % 32) != 0 || w.N <= 0 || w.K > 8192)
            throw std::invalid_argument("gemv_q8_0: invalid shape");
        DeviceGuard guard(device, "gemv_q8_0");
        if (w.q4 != nullptr && w.N >= 512)
        {
            const unsigned g4 = static_cast<unsigned>((w.N + 7) / 8);
            const unsigned g4x = static_cast<unsigned>((w.N + 3) / 4);
            switch (w.K)
            {
            case 256:
                gemv_q4k_packed_kernel<256><<<g4, 128, 0, stream>>>(w.q4, xq, xd, y, w.N);
                break;
            case 512:
                gemv_q4k_packed_kernel<512><<<g4, 128, 0, stream>>>(w.q4, xq, xd, y, w.N);
                break;
            case 2048:
                gemv_q4k_packed_g4_kernel<2048><<<g4x, 128, 0, stream>>>(w.q4, xq, xd, y, w.N);
                break;
            case 4096:
                gemv_q4k_packed_g4_kernel<4096><<<g4x, 128, 0, stream>>>(w.q4, xq, xd, y, w.N);
                break;
            case 8192:
                gemv_q4k_packed_g4_kernel<8192><<<g4x, 128, 0, stream>>>(w.q4, xq, xd, y, w.N);
                break;
            default:
                throw std::invalid_argument("gemv_q8_0: unsupported K");
            }
            QWEN4_CHECK(cudaGetLastError(), "gemv_q4k_packed launch", device);
            return;
        }
        const unsigned grid = static_cast<unsigned>((w.N + 7) / 8);
        switch (w.K)
        {
        case 256:
            gemv_q8_0_packed_kernel<8, 256><<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y, w.N);
            break;
        case 512:
            gemv_q8_0_packed_kernel<16, 512><<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y, w.N);
            break;
        case 2048:
            gemv_q8_0_packed_kernel<32, 2048><<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y,
                                                                       w.N);
            break;
        case 4096:
            gemv_q8_0_packed_kernel<32, 4096><<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y,
                                                                       w.N);
            break;
        case 8192:
            gemv_q8_0_packed_kernel<32, 8192><<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y,
                                                                       w.N);
            break;
        default:
            throw std::invalid_argument("gemv_q8_0: unsupported K");
        }
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0 launch", device);
    }

    void gemv_q4_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                   cudaStream_t stream)
    {
        ::q4k_dp4a::gemv_q4k_q8_1(w, xq, y, K, N, 1, device, stream);
    }

    void gemv_q5_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                   cudaStream_t stream)
    {
        if (K <= 0 || (K % 256) != 0 || N <= 0)
            throw std::invalid_argument("gemv_q5_k: invalid shape");
        DeviceGuard guard(device, "gemv_q5_k");
        gemv_q5k_q8_1_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
            static_cast<const uint4 *>(w), reinterpret_cast<const int *>(xq), y, K / 256, N);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q5_k launch", device);
    }

    void gemv_q6_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                   cudaStream_t stream)
    {
        ::q6k::gemv_q6k_q8_1_rows_cuda(static_cast<const uint8_t *>(w),
                                       reinterpret_cast<const ::q6k::Q8_1Block *>(xq), y, N, K,
                                       1, device, stream);
    }

    void gemv_q6_k_rows(const void *w, const Q81 *xq, float *y, int K, int N, int rows,
                        int device, cudaStream_t stream)
    {
        ::q6k::gemv_q6k_q8_1_rows_cuda(static_cast<const uint8_t *>(w),
                                       reinterpret_cast<const ::q6k::Q8_1Block *>(xq), y, N, K,
                                       rows, device, stream);
    }

    void gemv_q6_k_padded(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                          cudaStream_t stream)
    {
        gemv_q6_k_rows_padded(w, xq, y, K, N, 1, device, stream);
    }

    void gemv_q6_k_rows_padded(const void *w, const Q81 *xq, float *y, int K, int N, int rows,
                               int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 256) != 0 || N < 0 || rows < 1 || rows > 16)
            throw std::invalid_argument("gemv_q6_k_rows_padded: invalid shape");
        DeviceGuard guard(device, "gemv_q6_k_rows_padded");
        const int nb = K / 256;
        const unsigned blocks = static_cast<unsigned>((N + 7) / 8);
        const Q81Block *xq8 = reinterpret_cast<const Q81Block *>(xq);
        if (rows == 1)
            gemv_q6k_padded_rows_kernel<1><<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(w), xq8, y, N, nb, rows);
        else if (rows <= 4)
            gemv_q6k_padded_rows_kernel<4><<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(w), xq8, y, N, nb, rows);
        else if (rows <= 8)
            gemv_q6k_padded_rows_kernel<8><<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(w), xq8, y, N, nb, rows);
        else
            gemv_q6k_padded_rows_kernel<16><<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(w), xq8, y, N, nb, rows);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q6_k_rows_padded launch", device);
    }

    void gemv_kquant(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                     int device, cudaStream_t stream)
    {
        if (quant == 12)
            gemv_q4_k(w, xq, y, K, N, device, stream);
        else if (quant == 13)
            gemv_q5_k(w, xq, y, K, N, device, stream);
        else if (quant == 14)
            gemv_q6_k(w, xq, y, K, N, device, stream);
        else
            throw std::invalid_argument("gemv_kquant: unsupported quant type");
    }

    void gemv_f32(const float *w, const float *x, float *y, int K, int N, int device,
                  cudaStream_t stream)
    {
        if (K <= 0 || N <= 0)
            throw std::invalid_argument("gemv_f32: invalid shape");
        DeviceGuard guard(device, "gemv_f32");
        gemv_f32_kernel<<<(N + 3) / 4, 128, 0, stream>>>(w, x, y, K, N);
        QWEN4_CHECK(cudaGetLastError(), "gemv_f32 launch", device);
    }

    void gemv_bf16(const uint16_t *w, const float *x, float *y, int K, int N, int device,
                   cudaStream_t stream)
    {
        if (K <= 0 || N <= 0)
            throw std::invalid_argument("gemv_bf16: invalid shape");
        DeviceGuard guard(device, "gemv_bf16");
        gemv_bf16_kernel<<<(N + 3) / 4, 128, 0, stream>>>(w, x, y, K, N);
        QWEN4_CHECK(cudaGetLastError(), "gemv_bf16 launch", device);
    }

    void gemm_bf16_pair_decode(const uint16_t *wq, const uint16_t *wk, const float *x,
                               float *yq, float *yk, int K, int Nq, int Nk, int device,
                               cudaStream_t stream)
    {
        if (K <= 0 || (K % 8) != 0 || Nq <= 0 || Nk <= 0)
            throw std::invalid_argument("gemm_bf16_pair_decode: invalid shape");
        DeviceGuard guard(device, "gemm_bf16_pair_decode");
        const unsigned blocks = static_cast<unsigned>((Nq + Nk + 3) / 4);
        gemm_bf16_pair_decode_kernel<<<blocks, 128, 0, stream>>>(wq, wk, x, yq, yk, K, Nq, Nk);
        QWEN4_CHECK(cudaGetLastError(), "gemm_bf16_pair_decode launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
