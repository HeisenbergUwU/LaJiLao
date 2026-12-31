// MiniCPM-o MoE expert operator kernels for Turing sm_75.
#include "minicpm_o_moe_device.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        // Expert gate/up + SwiGLU. One block = 32 output rows of one expert.
        // grid.x = top_k * blocks_per_expert; block = 256 threads.
        // split_rank >= 0 selects intra-expert F/2 shard (compact weights).
        template <int QT>
        __global__ void __launch_bounds__(256) moe_gate_up_kernel(
            const uint8_t *__restrict__ gate_exps, const uint8_t *__restrict__ up_exps,
            const Q81Block *__restrict__ xq, const int32_t *__restrict__ ids,
            Q81Block *__restrict__ acts_q8, int chunks, int F, int split_rank)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72;
            const int expert_rows = (split_rank >= 0) ? (F / 2) : F;
            const int blocks_per_rank = expert_rows / 32;
            const int topk = static_cast<int>(blockIdx.x) / blocks_per_rank;
            const int rb = static_cast<int>(blockIdx.x) % blocks_per_rank;
            if (topk >= 8)
                return;
            const int eid = ids[topk];
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = tid & 7;
            const int first = lane & 24;
            const int row = rb * 32 + (tid >> 3);
            const size_t row_bytes = static_cast<size_t>(chunks) * (QT == 12 ? 144u : 176u);
            const size_t expert_bytes = row_bytes * static_cast<size_t>(expert_rows);
            const uint8_t *gbase = gate_exps + static_cast<size_t>(eid) * expert_bytes +
                                   static_cast<size_t>(row) * row_bytes;
            const uint8_t *ubase = up_exps + static_cast<size_t>(eid) * expert_bytes +
                                   static_cast<size_t>(row) * row_bytes;
            const uint4 *gw = reinterpret_cast<const uint4 *>(gbase);
            const uint4 *uw = reinterpret_cast<const uint4 *>(ubase);
            const int stride = qk_uint4_stride<QT>();
            __shared__ int tiles[8][kWordsPerChunk];
            {
                const int *xqi = reinterpret_cast<const int *>(xq);
#pragma unroll
                for (int idx = tid; idx < 8 * kWordsPerChunk; idx += 256)
                    tiles[idx / kWordsPerChunk][idx % kWordsPerChunk] = __ldg(xqi + idx);
            }
            __syncthreads();
            float s_g = 0.0f, s_u = 0.0f;
            for (int k = 0; k < chunks; ++k)
            {
                const int *act = &tiles[k][sb * 9];
                if (QT == 12)
                {
                    float dg, du;
                    qk_block_dot_pair<12>(gw, uw, sb, act, dg, du);
                    s_g += dg;
                    s_u += du;
                }
                else
                {
                    float dg, du;
                    qk_block_dot_pair<13>(gw, uw, sb, act, dg, du);
                    s_g += dg;
                    s_u += du;
                }
                gw += stride;
                uw += stride;
            }
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
            {
                s_g += __shfl_down_sync(0xffffffffu, s_g, delta, 8);
                s_u += __shfl_down_sync(0xffffffffu, s_u, delta, 8);
            }
            __shared__ float acts[32];
            if (sb == 0)
            {
                const float g = s_g;
                const float u = s_u;
                acts[row - rb * 32] = (g * sigmoidf_dev(g)) * u;
            }
            __syncthreads();
            if (tid < 32)
            {
                Q81Block *zb = acts_q8 + static_cast<size_t>(topk) * blocks_per_rank + rb;
                write_q8_block_from_warp(acts[tid], tid, zb);
            }
#else
            (void)gate_exps; (void)up_exps; (void)xq; (void)ids; (void)acts_q8; (void)chunks;
            (void)F; (void)split_rank;
#endif
        }

        // Expert down + weighted sum + shared expert add.
        // grid.x = N / 16; block = 128; loops top_k experts.
        // split_rank >= 0 selects one F/2 chunk per expert (compact weights).
        template <int QT, bool Signal = false>
        __global__ void __launch_bounds__(128) moe_down_kernel(
            const uint8_t *__restrict__ down_exps, const Q81Block *__restrict__ acts_q8,
            const int32_t *__restrict__ ids, const float *__restrict__ weights,
            const float *__restrict__ shared_out, const float *__restrict__ sg_out,
            float *__restrict__ y, int F, int N, int split_rank, int include_shared,
            int32_t *flag = nullptr, const int32_t *epoch = nullptr, int32_t *counter = nullptr)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;
            const int first = lane & 24;
            const int row = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
            if (row >= N)
                return;
            const int chunks = (split_rank >= 0) ? 1 : (F / 256);
            const int act_blocks = chunks * 8;
            const size_t row_bytes = static_cast<size_t>(chunks) * (QT == 13 ? 176u : 210u);
            const size_t expert_bytes = row_bytes * static_cast<size_t>(N);
            __shared__ int tiles[8][2 * kWordsPerChunk];
            if constexpr (QT == 13)
            {
                const int per = chunks * kWordsPerChunk;
                const int total = 8 * per;
                const int *ai = reinterpret_cast<const int *>(acts_q8);
                for (int idx = tid; idx < total; idx += 128)
                {
                    const int tp = idx / per;
                    const int off = idx - tp * per;
                    tiles[tp][off] = __ldg(ai + tp * per + off);
                }
                __syncthreads();
            }
            float sum = 0.0f;
            for (int topk = 0; topk < 8; ++topk)
            {
                const int eid = ids[topk];
                const Q81Block *aq = acts_q8 + static_cast<size_t>(topk) * act_blocks;
                const uint8_t *base = down_exps + static_cast<size_t>(eid) * expert_bytes +
                                      static_cast<size_t>(row) * row_bytes;
                float d = 0.0f;
                if (QT == 13)
                {
                    const uint4 *w = reinterpret_cast<const uint4 *>(base);
                    for (int k = 0; k < chunks; ++k)
                    {
                        const int *act = &tiles[topk][k * kWordsPerChunk + sb * 9];
                        d += qk_block_dot<13>(w, sb, first, act);
                        w += qk_uint4_stride<13>();
                    }
                }
                else
                {
                    for (int k = 0; k < chunks; ++k)
                    {
                        const Q81Block *q8 = aq + k * 8 + sb;
                        const uint8_t *blk = base + static_cast<size_t>(k) * 210u;
                        d += q6k_block_dot(blk, sb, q8);
                    }
                }
#pragma unroll
                for (int delta = 4; delta; delta >>= 1)
                    d += __shfl_down_sync(0xffffffffu, d, delta, 8);
                if (sb == 0)
                    sum += weights[topk] * d;
            }
            if (sb == 0)
                y[row] = sum + (include_shared ? (*sg_out) * shared_out[row] : 0.0f);
            if constexpr (Signal)
            {
                if (sb == 0)
                    __threadfence_system();
                __syncthreads();
                signal_grid_done(flag, epoch, counter);
            }
#else
            (void)down_exps; (void)acts_q8; (void)ids; (void)weights; (void)shared_out;
            (void)sg_out; (void)y; (void)F; (void)N; (void)split_rank;
            (void)include_shared; (void)flag; (void)epoch; (void)counter;
#endif
        }

    } // namespace

    void moe_expert_gate_up(int quant, const void *gate_exps, const void *up_exps,
                            const Q81 *xq, const int32_t *ids, Q81 *acts_q8, int device,
                            cudaStream_t stream, int split_rank)
    {
        constexpr int F = 512;
        constexpr int chunks = 2048 / 256;
        DeviceGuard guard(device, "moe_expert_gate_up");
        const int expert_rows = split_rank >= 0 ? F / 2 : F;
        const int grid = 8 * (expert_rows / 32);
        if (quant == 12)
            moe_gate_up_kernel<12><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, ids, acts_q8, chunks, F,
                split_rank);
        else if (quant == 13)
            moe_gate_up_kernel<13><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, ids, acts_q8, chunks, F,
                split_rank);
        else
            throw std::invalid_argument("moe_expert_gate_up: unsupported quant type");
        COMMON_CUDA_CHECK(cudaGetLastError(), "moe_expert_gate_up launch", device);
    }

    void moe_expert_down(int quant, const void *down_exps, const Q81 *acts_q8,
                         const int32_t *ids, const float *weights, const float *shared_out,
                         const float *sg_out, float *y, int device, cudaStream_t stream,
                         int split_rank, int include_shared)
    {
        constexpr int F = 512;
        constexpr int N = 2048;
        DeviceGuard guard(device, "moe_expert_down");
        const int grid = (N + 15) / 16;
        if (quant == 13)
            moe_down_kernel<13><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, weights, shared_out,
                sg_out, y, F, N, split_rank, include_shared);
        else if (quant == 14)
            moe_down_kernel<14><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, weights, shared_out,
                sg_out, y, F, N, split_rank, include_shared);
        else
            throw std::invalid_argument("moe_expert_down: unsupported quant type");
        COMMON_CUDA_CHECK(cudaGetLastError(), "moe_expert_down launch", device);
    }

    void moe_expert_down_signal(int quant, const void *down_exps, const Q81 *acts_q8,
                                const int32_t *ids, const float *weights, const float *shared_out,
                                const float *sg_out, float *y, int32_t *flag,
                                const int32_t *epoch, int32_t *counter, int device,
                                cudaStream_t stream, int split_rank, int include_shared)
    {
        constexpr int F = 512;
        constexpr int N = 2048;
        DeviceGuard guard(device, "moe_expert_down_signal");
        const int grid = (N + 15) / 16;
        if (quant == 13)
            moe_down_kernel<13, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, weights, shared_out,
                sg_out, y, F, N, split_rank, include_shared, flag, epoch, counter);
        else if (quant == 14)
            moe_down_kernel<14, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, weights, shared_out,
                sg_out, y, F, N, split_rank, include_shared, flag, epoch, counter);
        else
            throw std::invalid_argument("moe_expert_down_signal: unsupported quant type");
        COMMON_CUDA_CHECK(cudaGetLastError(), "moe_expert_down_signal launch", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
