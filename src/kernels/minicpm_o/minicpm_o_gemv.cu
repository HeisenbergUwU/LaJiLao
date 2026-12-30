// Fast Q4_K x Q8_1 GEMV for MiniCPM-o (Turing sm_75).
// One warp per output row; the 32 lanes are split into four 8-lane groups
// that process K-chunks in parallel (k = group, group+4, ...), increasing
// occupancy for the small dense matrices (N = 512..8192).
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "minicpm_o_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        __device__ __forceinline__ float half_bits_to_float_local(uint16_t bits)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
            return __half2float(__ushort_as_half(bits));
#else
            (void)bits;
            return 0.0f;
#endif
        }

        __device__ __forceinline__ void q4k_decode_lane(uint4 header, uint4 packed, int sb,
                                                        int first, float &scale, float &bias,
                                                        int (&q)[8])
        {
            const unsigned dm = __shfl_sync(0xffffffffu, header.x, first);
            const int shift = 8 * (sb & 3);
            const unsigned a = __shfl_sync(0xffffffffu, header.y, first) >> shift;
            const unsigned b = __shfl_sync(0xffffffffu, header.z, first) >> shift;
            const unsigned c = __shfl_sync(0xffffffffu, header.w, first) >> shift;
            const unsigned sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
            const unsigned mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
            const float d_w =
                half_bits_to_float_local(static_cast<uint16_t>(dm & 0xffffu));
            const float dmin = half_bits_to_float_local(static_cast<uint16_t>(dm >> 16));
            scale = d_w * static_cast<float>(sc);
            bias = -dmin * static_cast<float>(mn);
            const int src = first + (sb & 6);
            const int plane = 4 * (sb & 1);
            const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                q[i] = static_cast<int>(
                    (__shfl_sync(0xffffffffu, data[i], src) >> plane) & 0x0f0f0f0fu);
                q[i + 4] = static_cast<int>(
                    (__shfl_sync(0xffffffffu, data[i], src + 1) >> plane) & 0x0f0f0f0fu);
            }
        }

        __global__ void __launch_bounds__(128) gemv_q4k_fast_kernel(
            const uint4 *__restrict__ weights, const int *__restrict__ xq, float *__restrict__ y,
            int chunks, int N)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kMaxWords = 1200; // 16 chunks * 72 ints (K <= 4096)
            __shared__ int s_act[kMaxWords];
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int words = chunks * 72;
            for (int i = tid; i < words; i += 128)
                s_act[i] = __ldg(xq + i);
            __syncthreads();

            const int row = static_cast<int>(blockIdx.x) * 4 + warp;
            if (row >= N)
                return;
            const int sb = lane & 7;
            const int group = lane >> 3;
            const int first = group * 8;
            const uint4 *wrow = weights + static_cast<size_t>(row) * chunks * 9u;
            float acc = 0.0f;
            const int iters = (chunks + 3) / 4;
            for (int it = 0; it < iters; ++it)
            {
                const int k = group + it * 4;
                const bool valid_chunk = k < chunks;
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (valid_chunk)
                {
                    const uint4 *wk = wrow + static_cast<size_t>(k) * 9u;
                    if (lane == first)
                        header = __ldg(wk);
                    packed = __ldg(wk + 1 + sb);
                }
                float scale = 0.0f, bias = 0.0f;
                int q[8];
                q4k_decode_lane(header, packed, sb, first, scale, bias, q);
                if (valid_chunk)
                {
                    const int *act = &s_act[k * 72 + sb * 9];
                    const unsigned ds = static_cast<unsigned>(act[0]);
                    const float d8 =
                        half_bits_to_float_local(static_cast<uint16_t>(ds & 0xffffu));
                    int dot = 0;
                    int dot_sum = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const int a_val = act[i + 1];
                        dot = __dp4a(q[i], a_val, dot);
                        dot_sum = __dp4a(0x01010101, a_val, dot_sum);
                    }
                    const float s8 = d8 * static_cast<float>(dot_sum);
                    acc = fmaf(scale * d8, static_cast<float>(dot), fmaf(bias, s8, acc));
                }
            }
            acc = warp_sum_all(acc);
            if (lane == 0)
                y[row] = acc;
#else
            (void)weights;
            (void)xq;
            (void)y;
            (void)chunks;
            (void)N;
#endif
        }
    } // namespace

    void gemv_q4k_fast(const void *weights, const void *xq, float *y, int K, int N, int device,
                       cudaStream_t stream)
    {
        if (K <= 0 || (K % 256) != 0 || K > 4096 || N <= 0)
            throw std::invalid_argument("gemv_q4k_fast: invalid shape");
        set_device(device);
        const int chunks = K / 256;
        const int blocks = (N + 3) / 4;
        gemv_q4k_fast_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const uint4 *>(weights), static_cast<const int *>(xq), y, chunks, N);
        check_launch(cudaGetLastError(), "gemv_q4k_fast", device);
    }
} // namespace lajilao::models::minicpm_o::kernels
