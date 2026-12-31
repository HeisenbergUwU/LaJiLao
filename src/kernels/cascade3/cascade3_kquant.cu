// Cascade-3 Q4_K / Q5_K / Q6_K x Q8_1 kernels for Turing sm_75.
#include "lajilao/kernels/cascade3/cascade3_kquant.hpp"
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lajilao::models::cascade3::kernels
{
// Shared sm_75-safe device helpers for k-quant kernels.
__device__ __forceinline__ float half_bits_to_float(uint16_t bits)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
#else
    (void)bits;
    return 0.0f;
#endif
}

__device__ __forceinline__ float warp_reduce_sum_down(float v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
#endif
    return v;
}

namespace q4k_dp4a
{
    namespace
    {

        [[noreturn]] void throw_cuda_error(cudaError_t err, const char *expr, const char *op,
                                           int device, std::size_t bytes, const char *file,
                                           int line)
        {
            std::ostringstream msg;
            msg << "CUDA error in " << op << ": " << expr << " failed: device=" << device
                << " size=" << bytes << " code=" << static_cast<int>(err) << " ("
                << cudaGetErrorString(err) << ") at " << file << ":" << line;
            throw CudaError(msg.str());
        }

#define Q4K_CUDA_CHECK(expr, op, device, bytes)                                                                 \
    do                                                                                                          \
    {                                                                                                           \
        const cudaError_t q4k_err_ = (expr);                                                                    \
        if (q4k_err_ != cudaSuccess)                                                                            \
            throw_cuda_error(q4k_err_, #expr, (op), (device), (bytes), __FILE__, __LINE__);                     \
    } while (0)

        // Sets `device` for the duration of an API call and restores the caller's
        // previous device on exit. Functions take an explicit device_id; they
        // never depend on implicit current-device state.
        class DeviceGuard
        {
        public:
            DeviceGuard(int device, const char *op, std::size_t bytes)
                : device_(device), previous_(-1), changed_(false)
            {
                int prev = -1;
                Q4K_CUDA_CHECK(cudaGetDevice(&prev), op, device_, bytes);
                previous_ = prev;
                if (prev != device_)
                {
                    Q4K_CUDA_CHECK(cudaSetDevice(device_), op, device_, bytes);
                    changed_ = true;
                }
            }

            ~DeviceGuard() noexcept
            {
                if (changed_)
                {
                    // Best-effort restore; destructors cannot throw.
                    (void)cudaSetDevice(previous_);
                }
            }

            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;

        private:
            int device_;
            int previous_;
            bool changed_;
        };

        // 36-byte Q8_1 block, 4-byte aligned. `ds.x` = d, `ds.y` = s (Strata
        // convention: clamped sum of input floats; see header documentation).
        struct __align__(4) Q81Block
        {
            __half2 ds;
            int8_t qs[32];
        };
        static_assert(sizeof(Q81Block) == kQ81BlockBytes, "Q8_1 block must be 36 bytes");
        static_assert(alignof(Q81Block) == kQ81BlockAlignment, "Q8_1 block must be 4-byte aligned");

        // -----------------------------------------------------------------
        // Activation quantizer: FP32 -> Q8_1 (one warp = one 32-element block)
        // -----------------------------------------------------------------
        __global__ void __launch_bounds__(256, 4)
            quantize_f32_to_q8_1_kernel(const float *__restrict__ x,
                                        Q81Block *__restrict__ out, int n_total)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int blk_idx = static_cast<int>(blockIdx.x) * 8 + warp;
            const int base = blk_idx * 32;
            if (base >= n_total)
                return; // uniform across the warp

            const float v = __ldg(x + base + lane);
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }

            float d = 0.0f;
            float inv_d = 0.0f;
            if (lane == 0)
            {
                d = __fdiv_rn(amax, 127.0f);
                if (fabsf(d) > 65504.0f)
                    d = copysignf(65504.0f, d);
                inv_d = (amax != 0.0f && d != 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;
            }
            inv_d = __shfl_sync(0xffffffffu, inv_d, 0);

            int8_t q = 0;
            if (amax != 0.0f)
            {
                float qf = roundf(v * inv_d);
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                q = static_cast<int8_t>(qf);
            }

            Q81Block *dst = out + blk_idx;
            dst->qs[lane] = q;
            if (lane == 0)
            {
                float s = sum;
                if (s > 65504.0f)
                    s = 65504.0f;
                else if (s < -65504.0f)
                    s = -65504.0f;
                dst->ds = __halves2half2(__float2half(d), __float2half(s));
            }
#else
            (void)x;
            (void)out;
            (void)n_total;
#endif
        }

        // Decode one Q4_K sub-block for an 8-lane row group: shuffle the header
        // from the group leader, unpack scales/min and nibble planes, and return
        // the per-lane int4 word vector plus scale/bias.
        __device__ __forceinline__ void q4k_decode_lane_block(uint4 header, uint4 packed, int sb,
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
            const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
            const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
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

        // -----------------------------------------------------------------
        // Fused Q4_K x Q8_1 DP4A GEMV
        //
        // 128 threads / block = 16 rows / block, 8 lanes per row.
        // Each 8-lane group covers one 256-weight Q4_K super-block per K-loop
        // iteration: lane sb (0..7) owns one 32-weight sub-block. The lane
        // with lane&24 == lane loads the 16-byte Q4_K header (d, dmin, packed
        // scales); each lane loads a 16-byte vector of the 128-byte qs area
        // and the 8 lanes exchange nibble planes via warp shuffles.
        // Activation Q8_1 chunks (288 bytes = 72 ints) are staged in shared
        // memory double-buffered so one __syncthreads() per K-chunk protects
        // both the current write and the previous slot's readers.
        // -----------------------------------------------------------------
        template <int Tokens>
        __global__ void __launch_bounds__(128, 4)
            gemv_q4k_q8_1_kernel(const uint4 *__restrict__ weights,
                                 const int *__restrict__ xq,
                                 float *__restrict__ y,
                                 int chunks, int N, int T,
                                 int32_t *sflag = nullptr,
                                 const int32_t *s_epoch_dev = nullptr,
                                 int32_t s_epoch = 0,
                                 int32_t *scounter = nullptr)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72; // 8 Q8_1 blocks * 9 words (36 B)
            constexpr int kRowsPerBlock = 16;
            constexpr unsigned kFullMask = 0xffffffffu;

            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;      // sub-block within the 256-weight chunk
            const int first = lane & 24;  // first lane of this 8-lane row group
            const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid >> 3);
            const bool valid = row < N;
            const uint4 *w = weights +
                             static_cast<std::size_t>(valid ? row : 0) *
                                 static_cast<std::size_t>(chunks) * 9u;

            __shared__ int tile[2][Tokens][kWordsPerChunk];
            float sums[Tokens];
#pragma unroll
            for (int j = 0; j < Tokens; ++j)
                sums[j] = 0.0f;

            constexpr int kLoaders = 128 / Tokens;
            const int t_loader = tid / kLoaders;
            const int loader_lane = tid % kLoaders;

#pragma unroll 1
            for (int k = 0; k < chunks; ++k)
            {
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (valid && lane == first)
                    header = __ldg(w);
                if (valid)
                    packed = __ldg(w + 1 + sb);
                w += 9;

                const int slot = k & 1;
                const std::size_t base =
                    (static_cast<std::size_t>(t_loader) * static_cast<std::size_t>(chunks) +
                     static_cast<std::size_t>(k)) *
                    kWordsPerChunk;
#pragma unroll
                for (int offset = 0; offset < kWordsPerChunk; offset += kLoaders)
                {
                    const int i = offset + loader_lane;
                    if (i < kWordsPerChunk)
                        tile[slot][t_loader][i] =
                            (t_loader < T) ? __ldg(xq + base + i) : 0;
                }

                float scale, bias;
                int q[8];
                q4k_decode_lane_block(header, packed, sb, first, scale, bias, q);
                __syncthreads();

#pragma unroll
                for (int j = 0; j < Tokens; ++j)
                {
                    const int *act = &tile[slot][j][sb * 9];
                    const unsigned ds = static_cast<unsigned>(act[0]);
                    const float d8 = __half2float(__ushort_as_half(
                        static_cast<unsigned short>(ds & 0xffffu)));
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
                    sums[j] = fmaf(scale * d8, static_cast<float>(dot),
                                   fmaf(bias, s8, sums[j]));
                }
            }

#pragma unroll
            for (int j = 0; j < Tokens; ++j)
            {
                float sum = sums[j];
#pragma unroll
                for (int delta = 4; delta; delta >>= 1)
                    sum += __shfl_down_sync(kFullMask, sum, delta, 8);
                if (sb == 0 && valid && j < T)
                    y[static_cast<std::size_t>(j) * static_cast<std::size_t>(N) +
                      static_cast<std::size_t>(row)] = sum;
            }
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
            (void)weights;
            (void)xq;
            (void)y;
            (void)chunks;
            (void)N;
            (void)T;
            (void)sflag; (void)s_epoch_dev; (void)s_epoch; (void)scounter;
#endif
        }

        template <int Tokens>
        void launch_gemv_kernel(const uint4 *weights, const int *xq, float *y,
                                int chunks, int N, int T, cudaStream_t stream,
                                int32_t *sflag = nullptr,
                                const int32_t *s_epoch_dev = nullptr,
                                int32_t s_epoch = 0,
                                int32_t *scounter = nullptr)
        {
            const unsigned grid = static_cast<unsigned>((N + 15) / 16);
            gemv_q4k_q8_1_kernel<Tokens><<<grid, 128, 0, stream>>>(
                weights, xq, y, chunks, N, T, sflag, s_epoch_dev, s_epoch, scounter);
        }

        struct GemvT1MultiArgs
        {
            const uint4 *w[4];
            float *y[4];
            int n[4];
            int block_start[5];
            int nseg;
            int chunks;
        };

        __global__ void __launch_bounds__(128, 4)
            gemv_q4k_q8_1_multi_t1_kernel(
                const uint4 *__restrict__ w0, float *__restrict__ y0, int n0,
                const uint4 *__restrict__ w1, float *__restrict__ y1, int n1,
                const uint4 *__restrict__ w2, float *__restrict__ y2, int n2,
                const uint4 *__restrict__ w3, float *__restrict__ y3, int n3,
                int chunks, int b1, int b2, int b3, int nseg,
                const int *__restrict__ xq)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72;
            constexpr int kRowsPerBlock = 16;
            constexpr unsigned kFullMask = 0xffffffffu;
            const int bid = static_cast<int>(blockIdx.x);
            const uint4 *wbase;
            float *y;
            int N;
            int local_block;
            if (nseg <= 1 || bid < b1)
            {
                wbase = w0;
                y = y0;
                N = n0;
                local_block = bid;
            }
            else if (nseg <= 2 || bid < b2)
            {
                wbase = w1;
                y = y1;
                N = n1;
                local_block = bid - b1;
            }
            else if (bid < b3)
            {
                wbase = w2;
                y = y2;
                N = n2;
                local_block = bid - b2;
            }
            else
            {
                wbase = w3;
                y = y3;
                N = n3;
                local_block = bid - b3;
            }
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;
            const int first = lane & 24;
            const int row = local_block * kRowsPerBlock + (tid >> 3);
            const bool valid = row < N;
            const uint4 *w = wbase +
                             static_cast<std::size_t>(valid ? row : 0) *
                                 static_cast<std::size_t>(chunks) * 9u;

            __shared__ int tile[2][kWordsPerChunk];
            float sum = 0.0f;
            const int loader_lane = tid;
            // 128 threads cooperatively stage 72 activation words per K chunk.
            for (int k = 0; k < chunks; ++k)
            {
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (valid && lane == first)
                    header = __ldg(w);
                if (valid)
                    packed = __ldg(w + 1 + sb);
                w += 9;

                const int slot = k & 1;
                const int *src = xq + static_cast<std::size_t>(k) * kWordsPerChunk;
                if (loader_lane < kWordsPerChunk)
                    tile[slot][loader_lane] = __ldg(src + loader_lane);

                float scale, bias;
                int q[8];
                q4k_decode_lane_block(header, packed, sb, first, scale, bias, q);
                __syncthreads();

                const int *act = &tile[slot][sb * 9];
                const unsigned ds = static_cast<unsigned>(act[0]);
                const float d8 = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(ds & 0xffffu)));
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
                sum = fmaf(scale * d8, static_cast<float>(dot),
                           fmaf(bias, s8, sum));
            }

#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                sum += __shfl_down_sync(kFullMask, sum, delta, 8);
            if (sb == 0 && valid)
                y[static_cast<std::size_t>(row)] = sum;
#else
            (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
            (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
            (void)chunks; (void)b1; (void)b2; (void)b3; (void)nseg; (void)xq;
#endif
        }

    } // namespace

    void quantize_f32_to_q8_1(const float *x_f32, void *out_q8_1, std::int64_t n,
                              int device_id, cudaStream_t stream)
    {
        if (x_f32 == nullptr)
            throw std::invalid_argument("quantize_f32_to_q8_1: x_f32 is null");
        if (out_q8_1 == nullptr)
            throw std::invalid_argument("quantize_f32_to_q8_1: out_q8_1 is null");
        if (n <= 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: n must be positive (got n=" +
                                        std::to_string(n) + ")");
        if ((n % 32) != 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: n must be a multiple of 32 (got n=" +
                                        std::to_string(n) + ")");
        if (n > static_cast<std::int64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("quantize_f32_to_q8_1: n exceeds int range");
        if ((reinterpret_cast<std::uintptr_t>(x_f32) & 3u) != 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: x_f32 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(out_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument(
                "quantize_f32_to_q8_1: out_q8_1 must be 4-byte aligned");

        const std::size_t n_blocks = static_cast<std::size_t>(n / 32);
        const std::size_t out_bytes = n_blocks * kQ81BlockBytes;
        const std::size_t in_bytes = static_cast<std::size_t>(n) * sizeof(float);

        DeviceGuard guard(device_id, "quantize_f32_to_q8_1", in_bytes);
        const unsigned grid = static_cast<unsigned>((n_blocks + 7) / 8);
        quantize_f32_to_q8_1_kernel<<<grid, 256, 0, stream>>>(
            x_f32, static_cast<Q81Block *>(out_q8_1), static_cast<int>(n));
        Q4K_CUDA_CHECK(cudaGetLastError(),
                       "quantize_f32_to_q8_1 kernel launch", device_id,
                       std::max(in_bytes, out_bytes));
    }

    void gemv_q4k_q8_1(const void *weights, const void *x_q8_1, float *y_f32,
                       int K, int N, int T, int device_id, cudaStream_t stream)
    {
        if (weights == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: weights is null");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: x_q8_1 is null");
        if (y_f32 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: y_f32 is null");
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (N <= 0)
            throw std::invalid_argument("gemv_q4k_q8_1: N must be positive (got N=" +
                                        std::to_string(N) + ")");
        if (T < 1 || T > kMaxSmallT)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: T must be in [1, 16] (got T=" + std::to_string(T) + ")");
        if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: weights must be 16-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument("gemv_q4k_q8_1: x_q8_1 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(y_f32) & 3u) != 0)
            throw std::invalid_argument("gemv_q4k_q8_1: y_f32 must be 4-byte aligned");

        const int chunks = K / kQ4KBlockWeights;
        const std::size_t weight_bytes =
            static_cast<std::size_t>(N) * static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
        const std::size_t act_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K / kQ81BlockWeights) *
            kQ81BlockBytes;
        const std::size_t out_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * sizeof(float);

        const std::string launch_op =
            "gemv_q4k_q8_1 kernel launch [K=" + std::to_string(K) + " N=" +
            std::to_string(N) + " T=" + std::to_string(T) + "]";

        DeviceGuard guard(device_id, "gemv_q4k_q8_1", weight_bytes);
        const auto *w = static_cast<const uint4 *>(weights);
        const auto *xq = static_cast<const int *>(x_q8_1);
        if (T <= 1)
            launch_gemv_kernel<1>(w, xq, y_f32, chunks, N, T, stream);
        else if (T <= 4)
            launch_gemv_kernel<4>(w, xq, y_f32, chunks, N, T, stream);
        else if (T <= 8)
            launch_gemv_kernel<8>(w, xq, y_f32, chunks, N, T, stream);
        else
            launch_gemv_kernel<16>(w, xq, y_f32, chunks, N, T, stream);
        Q4K_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                       std::max(weight_bytes, std::max(act_bytes, out_bytes)));
    }

    void gemv_q4k_q8_1_signal(const void *weights, const void *x_q8_1, float *y_f32,
                              int K, int N, int device_id, cudaStream_t stream,
                              int32_t *signal_flag, const int32_t *epoch_dev,
                              int32_t epoch_scalar, int32_t *counter)
    {
        const int chunks = K / kQ4KBlockWeights;
        DeviceGuard guard(device_id, "gemv_q4k_q8_1_signal", 0);
        launch_gemv_kernel<1>(static_cast<const uint4 *>(weights),
                              static_cast<const int *>(x_q8_1), y_f32, chunks, N, 1,
                              stream, signal_flag, epoch_dev, epoch_scalar, counter);
        Q4K_CUDA_CHECK(cudaGetLastError(), "gemv_q4k_q8_1_signal launch", device_id, 0);
    }

    void gemv_q4k_q8_1_multi_t1(const GemvT1Segment *segments, int num_segments,
                                const void *x_q8_1, int device_id, cudaStream_t stream)
    {
        if (segments == nullptr || num_segments <= 0 || num_segments > 4)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: num_segments must be in [1,4]");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1_multi_t1: x_q8_1 is null");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: x_q8_1 must be 4-byte aligned");
        const int K = segments[0].K;
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: K must be a positive multiple of 256");
        const int chunks = K / kQ4KBlockWeights;
        GemvT1MultiArgs args{};
        args.nseg = num_segments;
        args.chunks = chunks;
        args.block_start[0] = 0;
        std::size_t total_weight_bytes = 0;
        for (int i = 0; i < num_segments; ++i)
        {
            const auto &s = segments[i];
            if (s.K != K)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: all segments must have the same K");
            if (s.weights == nullptr || s.y == nullptr)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: weights/y is null");
            if (s.N <= 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: N must be positive");
            if ((reinterpret_cast<std::uintptr_t>(s.weights) & 15u) != 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: weights must be 16-byte aligned");
            if ((reinterpret_cast<std::uintptr_t>(s.y) & 3u) != 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: y must be 4-byte aligned");
            args.w[i] = static_cast<const uint4 *>(s.weights);
            args.y[i] = s.y;
            args.n[i] = s.N;
            args.block_start[i + 1] = args.block_start[i] + (s.N + 15) / 16;
            total_weight_bytes += static_cast<std::size_t>(s.N) * chunks *
                                  kQ4KBlockBytes;
        }
        const std::size_t act_bytes =
            static_cast<std::size_t>(K / kQ81BlockWeights) * kQ81BlockBytes;
        DeviceGuard guard(device_id, "gemv_q4k_q8_1_multi_t1", total_weight_bytes);
        gemv_q4k_q8_1_multi_t1_kernel<<<args.block_start[num_segments], 128, 0, stream>>>(
            args.w[0], args.y[0], args.n[0], args.w[1], args.y[1], args.n[1],
            args.w[2], args.y[2], args.n[2], args.w[3], args.y[3], args.n[3],
            chunks, args.block_start[1], args.block_start[2], args.block_start[3],
            num_segments, static_cast<const int *>(x_q8_1));
        Q4K_CUDA_CHECK(cudaGetLastError(), "gemv_q4k_q8_1_multi_t1 launch", device_id,
                       std::max(total_weight_bytes, act_bytes));
    }

} // namespace q4k_dp4a
// sm_75 CUDA kernels for Q6_K dequantization and fused Q6_K x Q8_1 DP4A GEMV.
// No sm_80+ features are used: only byte loads, __half conversion, __dp4a and
// warp shuffles, compiled fixed for -DCMAKE_CUDA_ARCHITECTURES=75.



namespace q6k
{
namespace
{

[[noreturn]] void throw_cuda_error(cudaError_t err, const char *expr, int device_id,
                                   const char *context, std::size_t bytes, int k, int n)
{
    std::ostringstream msg;
    msg << "LAJILAO CUDA error: " << cudaGetErrorString(err) << " (code="
        << static_cast<int>(err) << "), device=" << device_id << ", op=" << expr
        << ", context=" << context << ", bytes=" << bytes << ", k=" << k << ", n=" << n;
    throw std::runtime_error(msg.str());
}

#define LAJILAO_CUDA_CHECK(expr, device_id, context, bytes, k, n)                 \
    do                                                                            \
    {                                                                             \
        const cudaError_t _lajilao_err = (expr);                                  \
        if (_lajilao_err != cudaSuccess)                                          \
            throw_cuda_error(_lajilao_err, #expr, (device_id), (context),         \
                             (bytes), (k), (n));                                  \
    } while (0)

void prepare_device(int device_id, int k, int n, std::size_t bytes, const char *context)
{
    if (device_id < 0)
        throw std::invalid_argument("Q6_K CUDA: device_id must be non-negative");
    int count = 0;
    LAJILAO_CUDA_CHECK(cudaGetDeviceCount(&count), device_id, context, bytes, k, n);
    if (device_id >= count)
        throw std::invalid_argument("Q6_K CUDA: device_id out of range");
    LAJILAO_CUDA_CHECK(cudaSetDevice(device_id), device_id, context, bytes, k, n);
    int major = 0;
    int minor = 0;
    LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id),
                       device_id, context, bytes, k, n);
    LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id),
                       device_id, context, bytes, k, n);
    if (major != 7 || minor != 5)
    {
        std::ostringstream msg;
        msg << "Q6_K CUDA kernels require sm_75 (compute capability 7.5); device=" << device_id
            << " has " << major << "." << minor << ", k=" << k << ", n=" << n
            << ", bytes=" << bytes << ", context=" << context;
        throw std::runtime_error(msg.str());
    }
}


// Q6_K blocks are 210 bytes (2-byte aligned), so ql/qh word addresses are
// always 2-byte aligned but may be 2 mod 4. Use two legal 16-bit loads.
__device__ __forceinline__ int load_u32_even(const uint8_t *p)
{
    const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}



// Multi-token variant: one warp per output row, loads each Q6_K weight block
// once and reuses it across up to 16 activation rows.
template <int Tokens>
__global__ void gemv_q6k_q8_1_rows_kernel(const uint8_t *__restrict__ w,
                                          const Q8_1Block *__restrict__ xq8,
                                          float *__restrict__ y,
                                          int n, int nb, int T)
{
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
    const uint8_t *row = w + static_cast<std::size_t>(warp_global) *
                                 static_cast<std::size_t>(nb) * Q6K_BLOCK_BYTES;
    const int sub32 = static_cast<int>(0xE0E0E0E0u);
    const std::size_t token_stride = static_cast<std::size_t>(nb) * 8u;

    float acc[Tokens];
#pragma unroll
    for (int ti = 0; ti < Tokens; ++ti)
        acc[ti] = 0.0f;

    for (int kb = lane_grp; kb < nb; kb += 4)
    {
        const uint8_t *blk = row + static_cast<std::size_t>(kb) * Q6K_BLOCK_BYTES;
        const float d = half_bits_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
        const int sc0 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t]));
        const int sc1 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t + 1]));
        int packed[8];
#pragma unroll
        for (int wi = 0; wi < 8; ++wi)
        {
            const int qlw = load_u32_even(blk + ql_seg_off + wi * 4);
            const int qhw = load_u32_even(blk + qh_seg_off + wi * 4);
            packed[wi] = ((qlw >> nib_shift) & 0x0F0F0F0F) |
                         (((qhw >> hi_shift) & 0x03030303) << 4);
        }
        const Q8_1Block *qbase = xq8 + static_cast<std::size_t>(kb) * 8 + seg;
#pragma unroll
        for (int ti = 0; ti < Tokens; ++ti)
        {
            const int token = ti;
            const Q8_1Block *q8 = qbase + static_cast<std::size_t>(token) * token_stride;
            const float d8 = half_bits_to_float(q8->d);
            const uint8_t *qs8 = reinterpret_cast<const uint8_t *>(q8->qs);
            int sumi0 = 0;
            int sumi1 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi0 = __dp4a(packed[wi], u, sumi0);
                sumi0 = __dp4a(sub32, u, sumi0);
            }
#pragma unroll
            for (int wi = 4; wi < 8; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi1 = __dp4a(packed[wi], u, sumi1);
                sumi1 = __dp4a(sub32, u, sumi1);
            }
            const float combined = static_cast<float>(sc0) * static_cast<float>(sumi0) +
                                   static_cast<float>(sc1) * static_cast<float>(sumi1);
            if (token < T)
                acc[ti] += d * d8 * combined;
        }
    }
#pragma unroll
    for (int ti = 0; ti < Tokens; ++ti)
    {
        const float sum = warp_reduce_sum_down(acc[ti]);
        if (lane == 0 && ti < T)
            y[static_cast<std::size_t>(ti) * static_cast<std::size_t>(n) +
              static_cast<std::size_t>(warp_global)] = sum;
    }
}

constexpr int kWarpsPerBlock = 8;
constexpr int kPackedBlockBytes = 288;
constexpr int kPackedBlockU4 = kPackedBlockBytes / 16;

__device__ __forceinline__ int q6k_decode_signed_elem(const uint8_t *blk, int e)
{
    const int h = e >> 7;
    const int rem = e & 127;
    const int t = rem >> 5;
    const int l = rem & 31;
    const int ql_off = h * 64 + ((t & 1) ? 32 : 0) + l;
    const int qh_off = 128 + h * 32 + l;
    const int nib_shift = (t >= 2) ? 4 : 0;
    const int q = (static_cast<int>((blk[ql_off] >> nib_shift) & 0x0Fu) |
                   ((static_cast<int>(blk[qh_off] >> (2 * t)) & 3) << 4)) -
                  32;
    return q;
}

__global__ void repack_q6k_i8_kernel(const uint8_t *__restrict__ src,
                                     uint8_t *__restrict__ dst, long long total_blocks)
{
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                             static_cast<int>(threadIdx.x)) >> 5;
    if (warp_global >= total_blocks)
        return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint8_t *blk = src + static_cast<size_t>(warp_global) * Q6K_BLOCK_BYTES;
    uint8_t *out = dst + static_cast<size_t>(warp_global) * kPackedBlockBytes;
    if (lane < 16)
        out[lane] = blk[192 + lane];
    if (lane == 16)
    {
        out[16] = blk[208];
        out[17] = blk[209];
    }
    unsigned long long pack = 0;
    const int base = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const unsigned long long b =
            static_cast<unsigned char>(static_cast<signed char>(
                q6k_decode_signed_elem(blk, base + j)));
        pack |= b << (8 * j);
    }
    *reinterpret_cast<unsigned long long *>(out + 32 + lane * 8) = pack;
}

template <int Tokens>
__global__ void __launch_bounds__(128, 4)
    gemv_q6k_i8_kernel(const uint4 *__restrict__ weights, const int *__restrict__ xq,
                       float *__restrict__ y, int nb, int N, int T)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kWordsPerChunk = 72;
    constexpr int kRowsPerBlock = 16;
    constexpr unsigned kFullMask = 0xffffffffu;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int sb = lane & 7;
    const int first = lane & 24;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid >> 3);
    const bool valid = row < N;
    const uint4 *wrow = weights + static_cast<size_t>(valid ? row : 0) *
                                     static_cast<size_t>(nb) *
                                     static_cast<size_t>(kPackedBlockU4);

    __shared__ int tile[2][Tokens][kWordsPerChunk];
    float sums[Tokens];
#pragma unroll
    for (int j = 0; j < Tokens; ++j)
        sums[j] = 0.0f;
    constexpr int kLoaders = 128 / Tokens;
    const int t_loader = tid / kLoaders;
    const int loader_lane = tid % kLoaders;

#pragma unroll 1
    for (int k = 0; k < nb; ++k)
    {
        const int slot = k & 1;
        const std::size_t base =
            (static_cast<std::size_t>(t_loader) * static_cast<std::size_t>(nb) +
             static_cast<std::size_t>(k)) * kWordsPerChunk;
#pragma unroll
        for (int offset = 0; offset < kWordsPerChunk; offset += kLoaders)
        {
            const int i = offset + loader_lane;
            if (i < kWordsPerChunk)
                tile[slot][t_loader][i] = (t_loader < T) ? __ldg(xq + base + i) : 0;
        }
        const uint4 *wb = wrow + static_cast<size_t>(k) * kPackedBlockU4;
        const uint4 w0 = __ldg(wb + 2 + sb * 2);
        const uint4 w1 = __ldg(wb + 3 + sb * 2);
        const uint8_t *wbb = reinterpret_cast<const uint8_t *>(wb);
        const uint16_t scpair =
            *reinterpret_cast<const uint16_t *>(wbb + sb * 2);
        const int sc0 = static_cast<int>(static_cast<int8_t>(scpair & 0xffu));
        const int sc1 = static_cast<int>(static_cast<int8_t>(scpair >> 8));
        unsigned d_bits = 0;
        if (sb == 0)
            d_bits = static_cast<unsigned>(wbb[16]) |
                     (static_cast<unsigned>(wbb[17]) << 8);
        d_bits = __shfl_sync(kFullMask, d_bits, first);
        const float d = half_bits_to_float(static_cast<uint16_t>(d_bits));
        __syncthreads();

#pragma unroll
        for (int j = 0; j < Tokens; ++j)
        {
            const int *act = &tile[slot][j][sb * 9];
            const unsigned ds = static_cast<unsigned>(act[0]);
            const float d8 = __half2float(__ushort_as_half(
                static_cast<unsigned short>(ds & 0xffffu)));
            int dot0 = 0;
            int dot1 = 0;
            dot0 = __dp4a(static_cast<int>(w0.x), act[1], dot0);
            dot0 = __dp4a(static_cast<int>(w0.y), act[2], dot0);
            dot0 = __dp4a(static_cast<int>(w0.z), act[3], dot0);
            dot0 = __dp4a(static_cast<int>(w0.w), act[4], dot0);
            dot1 = __dp4a(static_cast<int>(w1.x), act[5], dot1);
            dot1 = __dp4a(static_cast<int>(w1.y), act[6], dot1);
            dot1 = __dp4a(static_cast<int>(w1.z), act[7], dot1);
            dot1 = __dp4a(static_cast<int>(w1.w), act[8], dot1);
            const float combined =
                static_cast<float>(sc0) * static_cast<float>(dot0) +
                static_cast<float>(sc1) * static_cast<float>(dot1);
            sums[j] += d * d8 * combined;
        }
    }

#pragma unroll
    for (int j = 0; j < Tokens; ++j)
    {
        float sum = sums[j];
#pragma unroll
        for (int delta = 4; delta; delta >>= 1)
            sum += __shfl_down_sync(kFullMask, sum, delta, 8);
        if (sb == 0 && valid && j < T)
            y[static_cast<std::size_t>(j) * static_cast<std::size_t>(N) +
              static_cast<std::size_t>(row)] = sum;
    }
#else
    (void)weights; (void)xq; (void)y; (void)nb; (void)N; (void)T;
#endif
}

template <int Tokens>
void launch_q6k_i8(const uint4 *d_w, const int *d_xq, float *d_y, int n, int k, int rows,
                   int device_id, cudaStream_t stream)
{
    const int nb = k / QK_K;
    const int blocks = (n + 15) / 16;
    gemv_q6k_i8_kernel<Tokens><<<blocks, 128, 0, stream>>>(d_w, d_xq, d_y, nb, n, rows);
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(nb) * kPackedBlockBytes;
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "gemv_q6k_q8_1_rows_i8 launch",
                       w_bytes, k, n);
}

template <int Tokens>
void launch_q6k_rows(const uint8_t *d_w, const Q8_1Block *d_x_q8, float *d_y,
                     int n, int k, int rows, int device_id, cudaStream_t stream)
{
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    const int nb = k / QK_K;
    const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_q6k_q8_1_rows_kernel<Tokens><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        d_w, d_x_q8, d_y, n, nb, rows);
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "gemv_q6k_q8_1_rows launch",
                       w_bytes + x_bytes + y_bytes, k, n);
}

} // namespace

void gemv_q6k_q8_1_rows_cuda(const uint8_t *d_w, const Q8_1Block *d_x_q8, float *d_y,
                             int n, int k, int rows, int device_id, cudaStream_t stream)
{
    (void)q6k_row_bytes(k);
    if (k <= 0)
        throw std::invalid_argument("Q6_K CUDA gemv rows: K must be a positive multiple of 256");
    if (n < 0)
        throw std::invalid_argument("Q6_K CUDA gemv rows: N must be non-negative");
    if (rows < 1 || rows > 16)
        throw std::invalid_argument("Q6_K CUDA gemv rows: rows must be in [1, 16]");
    if (n == 0)
        return;
    if (d_w == nullptr || d_x_q8 == nullptr || d_y == nullptr)
        throw std::invalid_argument("Q6_K CUDA gemv rows: null device pointer");
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    prepare_device(device_id, k, n, w_bytes + x_bytes + y_bytes, "gemv_q6k_q8_1_rows");
    if (rows <= 1)
        launch_q6k_rows<1>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else if (rows <= 4)
        launch_q6k_rows<4>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else if (rows <= 8)
        launch_q6k_rows<8>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else
        launch_q6k_rows<16>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
}

std::size_t q6k_packed_i8_bytes(int n, int k)
{
    if (k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K packed bytes: K must be a positive multiple of 256");
    if (n < 0)
        throw std::invalid_argument("Q6_K packed bytes: N must be non-negative");
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k / QK_K) *
           kPackedBlockBytes;
}

void repack_q6k_to_i8_cuda(const uint8_t *d_src_q6k, uint8_t *d_dst_packed, int n, int k,
                           int device_id, cudaStream_t stream)
{
    if (n <= 0 || k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K repack: invalid n/k");
    if (d_src_q6k == nullptr || d_dst_packed == nullptr)
        throw std::invalid_argument("Q6_K repack: null pointer");
    const long long total_blocks = static_cast<long long>(n) * (k / QK_K);
    const std::size_t bytes = static_cast<std::size_t>(total_blocks) * Q6K_BLOCK_BYTES;
    prepare_device(device_id, k, n, bytes, "repack_q6k_to_i8");
    const int want_warps = 8;
    const int blocks = static_cast<int>((total_blocks + want_warps - 1) / want_warps);
    repack_q6k_i8_kernel<<<blocks, want_warps * 32, 0, stream>>>(d_src_q6k, d_dst_packed,
                                                                 total_blocks);
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "repack_q6k_to_i8 launch", bytes, k, n);
}

void gemv_q6k_q8_1_rows_i8_cuda(const uint8_t *d_w_packed, const Q8_1Block *d_x_q8, float *d_y,
                                int n, int k, int rows, int device_id, cudaStream_t stream)
{
    if (k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K i8 gemv: K must be a positive multiple of 256");
    if (n <= 0 || rows < 1 || rows > 16)
        throw std::invalid_argument("Q6_K i8 gemv: invalid n/rows");
    if (d_w_packed == nullptr || d_x_q8 == nullptr || d_y == nullptr)
        throw std::invalid_argument("Q6_K i8 gemv: null pointer");
    const std::size_t w_bytes = q6k_packed_i8_bytes(n, k);
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    prepare_device(device_id, k, n, w_bytes + x_bytes + y_bytes, "gemv_q6k_q8_1_rows_i8");
    const auto *w = reinterpret_cast<const uint4 *>(d_w_packed);
    const auto *xq = reinterpret_cast<const int *>(d_x_q8);
    if (rows <= 1)
        launch_q6k_i8<1>(w, xq, d_y, n, k, rows, device_id, stream);
    else if (rows <= 4)
        launch_q6k_i8<4>(w, xq, d_y, n, k, rows, device_id, stream);
    else if (rows <= 8)
        launch_q6k_i8<8>(w, xq, d_y, n, k, rows, device_id, stream);
    else
        launch_q6k_i8<16>(w, xq, d_y, n, k, rows, device_id, stream);
}

} // namespace q6k
namespace q6k
{
std::size_t q6k_row_bytes(int k)
{
    if (k < 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K row length must be a non-negative multiple of 256");
    return static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
}
}



    namespace
    {
        __device__ __forceinline__ void q4k_decode_scales(const uint4 &header, int sb,
                                                          unsigned &sc, unsigned &mn)
        {
            const int shift = 8 * (sb & 3);
            const unsigned a = header.y >> shift;
            const unsigned b = header.z >> shift;
            const unsigned c = header.w >> shift;
            sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
            mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
        }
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
            set_device(device);
            gemv_q5k_q8_1_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
                static_cast<const uint4 *>(w), reinterpret_cast<const int *>(xq), y, K / 256,
                N);
            check_launch(cudaGetLastError(), "gemv_q5_k launch", device);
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
            set_device(device);
            gemv_q5k_q8_1_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
                static_cast<const uint4 *>(w), reinterpret_cast<const int *>(xq), y, K / 256,
                N, signal_flag, epoch_dev, epoch_scalar, counter);
            check_launch(cudaGetLastError(), "gemv_q5_k_signal launch", device);
        }
        else
            gemv_kquant(quant, w, xq, y, K, N, device, stream);
    }
} // namespace lajilao::models::cascade3::kernels
