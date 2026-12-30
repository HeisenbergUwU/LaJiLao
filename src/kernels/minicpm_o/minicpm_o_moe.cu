// MiniCPM-o Q4_K expert-down kernel (Qwen4's kernel handles Q5_K/Q6_K only).
// Reuses the sm_75 block-dot device helpers from Qwen4 without modifying them.
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "minicpm_o_common.cuh"
#include "../qwen4/qwen4_moe_device.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        namespace qdev = ::lajilao::models::qwen4::kernels;

        // Q4_K down: grid.x = N/16 blocks, 128 threads; loops top_k=8 experts.
        template <bool Signal = false>
        __global__ void __launch_bounds__(128) moe_down_q4k_kernel(
            const uint8_t *__restrict__ down_exps, const ::lajilao::models::qwen4::Q81Block *__restrict__ acts_q8,
            const int32_t *__restrict__ ids, const float *__restrict__ weights,
            const float *__restrict__ shared_out, const float *__restrict__ sg_out,
            float *__restrict__ y, int F, int N, int split_rank, int include_shared,
            int32_t *flag = nullptr, const int32_t *epoch = nullptr,
            int32_t *counter = nullptr)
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
            const size_t row_bytes = static_cast<size_t>(chunks) * 144u;
            const size_t expert_bytes = row_bytes * static_cast<size_t>(N);
            __shared__ int tiles[8][2 * kWordsPerChunk];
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
            float sum = 0.0f;
            for (int topk = 0; topk < 8; ++topk)
            {
                const int eid = ids[topk];
                const uint8_t *base = down_exps + static_cast<size_t>(eid) * expert_bytes +
                                      static_cast<size_t>(row) * row_bytes;
                float d = 0.0f;
                const uint4 *w = reinterpret_cast<const uint4 *>(base);
                for (int k = 0; k < chunks; ++k)
                {
                    const int *act = &tiles[topk][k * kWordsPerChunk + sb * 9];
                    d += qdev::qk_block_dot<12>(w, sb, first, act);
                    w += 9;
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
                qdev::signal_grid_done(flag, epoch, counter);
            }
#else
            (void)down_exps; (void)acts_q8; (void)ids; (void)weights; (void)shared_out;
            (void)sg_out; (void)y; (void)F; (void)N; (void)split_rank; (void)include_shared;
            (void)flag; (void)epoch; (void)counter;
#endif
        }
    } // namespace

    void moe_expert_down_q4k(const void *down_exps, const void *acts_q8, const int32_t *ids,
                             const float *weights, const float *shared_out, const float *sg_out,
                             float *y, int F, int N, int split_rank, int include_shared,
                             int device, cudaStream_t stream)
    {
        set_device(device);
        const int grid = (N + 15) / 16;
        moe_down_q4k_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(down_exps), static_cast<const ::lajilao::models::qwen4::Q81Block *>(acts_q8),
            ids, weights, shared_out, sg_out, y, F, N, split_rank, include_shared);
        check_launch(cudaGetLastError(), "moe_expert_down_q4k", device);
    }
} // namespace lajilao::models::minicpm_o::kernels
