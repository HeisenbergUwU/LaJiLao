// Cascade-3 routed MoE expert kernels (relu^2 up/down, no gate projection).
// One warp per output row for good occupancy on the 2688/1856-wide matrices.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        template <int Quant>
        __global__ void __launch_bounds__(256) moe_expert_up_kernel(
            const uint8_t *__restrict__ up_exps, const Q81 *__restrict__ xq,
            const int32_t *__restrict__ ids, float *__restrict__ out, int nb, int F,
            int topk)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kBlockBytes = Quant == 6 ? kQ5BlockBytes : kQ8BlockBytes;
            const int slot = static_cast<int>(blockIdx.y);
            if (slot >= topk)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= F)
                return;
            const int expert = ids[slot];
            const size_t expert_bytes =
                static_cast<size_t>(F) * static_cast<size_t>(nb) * kBlockBytes;
            const uint8_t *wrow = up_exps + static_cast<size_t>(expert) * expert_bytes +
                                  static_cast<size_t>(row) * nb * kBlockBytes;
            float acc = 0.0f;
            for (int b = lane; b < nb; b += 32)
            {
                const uint8_t *blk = wrow + static_cast<size_t>(b) * kBlockBytes;
                if constexpr (Quant == 6)
                    acc += dot_q5_0_block_f32(blk, xq + b);
                else
                    acc += dot_q8_0_block_f32(blk, xq + b);
            }
            acc = warp_sum_all(acc);
            if (lane == 0)
                out[slot * F + row] = acc;
#else
            (void)up_exps; (void)xq; (void)ids; (void)out; (void)nb; (void)F; (void)topk;
#endif
        }

        template <int Quant>
        __global__ void __launch_bounds__(256) moe_expert_down_kernel(
            const uint8_t *__restrict__ down_exps, const Q81 *__restrict__ acts_q8,
            const int32_t *__restrict__ ids, const float *__restrict__ wts,
            const float *__restrict__ shared_out, float *__restrict__ y, int nb, int N,
            int topk)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kBlockBytes = Quant == 6 ? kQ5BlockBytes : kQ8BlockBytes;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;
            const size_t expert_bytes =
                static_cast<size_t>(N) * static_cast<size_t>(nb) * kBlockBytes;
            float total = 0.0f;
            for (int slot = 0; slot < topk; ++slot)
            {
                const int expert = ids[slot];
                const uint8_t *wrow =
                    down_exps + static_cast<size_t>(expert) * expert_bytes +
                    static_cast<size_t>(row) * nb * kBlockBytes;
                const Q81 *act = acts_q8 + static_cast<size_t>(slot) * nb;
                float acc = 0.0f;
                for (int b = lane; b < nb; b += 32)
                {
                    const uint8_t *blk = wrow + static_cast<size_t>(b) * kBlockBytes;
                    if constexpr (Quant == 6)
                        acc += dot_q5_0_block_f32(blk, act + b);
                    else
                        acc += dot_q8_0_block_f32(blk, act + b);
                }
                acc = warp_sum_all(acc);
                total = fmaf(wts[slot], acc, total);
            }
            if (lane == 0)
                y[row] = total + shared_out[row];
#else
            (void)down_exps; (void)acts_q8; (void)ids; (void)wts; (void)shared_out; (void)y;
            (void)nb; (void)N; (void)topk;
#endif
        }
    } // namespace

    void moe_expert_up(int quant, const void *up_exps, const Q81 *xq, const int32_t *ids,
                       float *out, int K, int F, int topk, int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 32) != 0 || F <= 0 || topk <= 0)
            throw std::invalid_argument("moe_expert_up: invalid shape");
        set_device(device);
        const dim3 grid((F + 7) / 8, topk);
        if (quant == 6)
            moe_expert_up_kernel<6><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(up_exps), xq, ids, out, K / 32, F, topk);
        else if (quant == 8)
            moe_expert_up_kernel<8><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(up_exps), xq, ids, out, K / 32, F, topk);
        else
            throw std::invalid_argument("moe_expert_up: unsupported quant type " +
                                        std::to_string(quant));
        check_launch(cudaGetLastError(), "moe_expert_up", device);
    }

    void moe_expert_down(int quant, const void *down_exps, const Q81 *acts_q8,
                         const int32_t *ids, const float *wts, const float *shared_out,
                         float *y, int K, int N, int topk, int device,
                         cudaStream_t stream)
    {
        if (K <= 0 || (K % 32) != 0 || N <= 0 || topk <= 0)
            throw std::invalid_argument("moe_expert_down: invalid shape");
        set_device(device);
        const unsigned grid = static_cast<unsigned>((N + 7) / 8);
        if (quant == 6)
            moe_expert_down_kernel<6><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, wts, shared_out, y,
                K / 32, N, topk);
        else if (quant == 8)
            moe_expert_down_kernel<8><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, ids, wts, shared_out, y,
                K / 32, N, topk);
        else
            throw std::invalid_argument("moe_expert_down: unsupported quant type " +
                                        std::to_string(quant));
        check_launch(cudaGetLastError(), "moe_expert_down", device);
    }
} // namespace lajilao::models::cascade3::kernels
