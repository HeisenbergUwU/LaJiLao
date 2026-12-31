// MiniCPM-o quantize / k-quant GEMV wrappers for Turing sm_75.
#include "minicpm_o_device_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        // ---------------- Q5_K x Q8_1 GEMV ----------------
        // 128 threads/block = 16 rows/block, 8 lanes/row (like q4k_dp4a).
        __global__ void __launch_bounds__(128) gemv_q5k_q8_1_kernel(
            const uint4 *__restrict__ weights, const int *__restrict__ xq, float *__restrict__ y,
            int chunks, int N, int32_t *sflag = nullptr,
            const int32_t *s_epoch_dev = nullptr, int32_t s_epoch = 0,
            int32_t *scounter = nullptr)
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
                header.x = __shfl_sync(kFullMask, header.x, first);
                header.y = __shfl_sync(kFullMask, header.y, first);
                header.z = __shfl_sync(kFullMask, header.z, first);
                header.w = __shfl_sync(kFullMask, header.w, first);
                const unsigned dm = header.x;
                unsigned sc, mn;
                q4k_decode_scales(header, sb, sc, mn);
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
            if (sflag)
            {
                if (sb == 0 && valid)
                    __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0)
                {
                    const int done = atomicAdd(scounter, 1) + 1;
                    if (done == static_cast<int>(gridDim.x))
                    {
                        *scounter = 0;
                        __threadfence_system();
                        const int32_t e =
                            s_epoch_dev
                                ? *reinterpret_cast<const volatile int32_t *>(s_epoch_dev)
                                : s_epoch;
                        *reinterpret_cast<volatile int32_t *>(sflag) = e;
                    }
                }
            }
#else
            (void)weights; (void)xq; (void)y; (void)chunks; (void)N;
            (void)sflag; (void)s_epoch_dev; (void)s_epoch; (void)scounter;
#endif
        }

    } // namespace

    void quantize_q8_1(const float *x, Q81 *out, int n, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 32) != 0)
            throw std::invalid_argument("quantize_q8_1: n must be a positive multiple of 32");
        q4k_dp4a::quantize_f32_to_q8_1(x, out, n, device, stream);
    }

    void gemv_kquant(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                     int device, cudaStream_t stream)
    {
        if (quant == 12)
            q4k_dp4a::gemv_q4k_q8_1(w, xq, y, K, N, 1, device, stream);
        else if (quant == 13)
        {
            if (K <= 0 || (K % 256) != 0 || N <= 0)
                throw std::invalid_argument("gemv_q5_k: invalid shape");
            DeviceGuard guard(device, "gemv_q5_k");
            gemv_q5k_q8_1_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
                static_cast<const uint4 *>(w), reinterpret_cast<const int *>(xq), y, K / 256,
                N);
            COMMON_CUDA_CHECK(cudaGetLastError(), "gemv_q5_k launch", device);
        }
        else if (quant == 14)
            q6k::gemv_q6k_q8_1_rows_cuda(static_cast<const uint8_t *>(w),
                                           reinterpret_cast<const q6k::Q8_1Block *>(xq), y,
                                           N, K, 1, device, stream);
        else
            throw std::invalid_argument("gemv_kquant: unsupported quant type");
    }

    void gemv_kquant_signal(int quant, const void *w, const Q81 *xq, float *y, int K,
                            int N, int device, cudaStream_t stream, int32_t *signal_flag,
                            const int32_t *epoch_dev, int32_t epoch_scalar,
                            int32_t *counter)
    {
        if (quant == 12)
        {
            q4k_dp4a::gemv_q4k_q8_1_signal(w, xq, y, K, N, device, stream, signal_flag,
                                             epoch_dev, epoch_scalar, counter);
        }
        else if (quant == 13)
        {
            if (K <= 0 || (K % 256) != 0 || N <= 0)
                throw std::invalid_argument("gemv_q5_k_signal: invalid shape");
            DeviceGuard guard(device, "gemv_q5_k_signal");
            gemv_q5k_q8_1_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
                static_cast<const uint4 *>(w), reinterpret_cast<const int *>(xq), y, K / 256,
                N, signal_flag, epoch_dev, epoch_scalar, counter);
            COMMON_CUDA_CHECK(cudaGetLastError(), "gemv_q5_k_signal launch", device);
        }
        else
            gemv_kquant(quant, w, xq, y, K, N, device, stream);
    }
} // namespace lajilao::models::minicpm_o::kernels
