// Cascade-3 dense GEMV kernels (Q5_0 / Q8_0 GGUF blocks x Q8_1 activations).
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        // One warp per output row (32 lanes stride over the K/32 blocks).
        template <int Quant>
        __global__ void __launch_bounds__(256) gemv_raw_kernel(
            const uint8_t *__restrict__ w, const Q81 *__restrict__ xq,
            float *__restrict__ y, int nb, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kBlockBytes = Quant == 6 ? kQ5BlockBytes : kQ8BlockBytes;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;
            const uint8_t *wrow = w + static_cast<size_t>(row) * nb * kBlockBytes;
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
                y[row] = acc;
#else
            (void)w; (void)xq; (void)y; (void)nb; (void)N;
#endif
        }
    } // namespace

    void gemv_q5_0(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                   cudaStream_t stream)
    {
        if (K <= 0 || (K % 32) != 0 || N <= 0)
            throw std::invalid_argument("gemv_q5_0: invalid shape");
        set_device(device);
        gemv_raw_kernel<6><<<(N + 7) / 8, 256, 0, stream>>>(
            static_cast<const uint8_t *>(w), xq, y, K / 32, N);
        check_launch(cudaGetLastError(), "gemv_q5_0", device);
    }

    void gemv_q8_0_raw(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                       cudaStream_t stream)
    {
        if (K <= 0 || (K % 32) != 0 || N <= 0)
            throw std::invalid_argument("gemv_q8_0_raw: invalid shape");
        set_device(device);
        gemv_raw_kernel<8><<<(N + 7) / 8, 256, 0, stream>>>(
            static_cast<const uint8_t *>(w), xq, y, K / 32, N);
        check_launch(cudaGetLastError(), "gemv_q8_0_raw", device);
    }

} // namespace lajilao::models::cascade3::kernels
