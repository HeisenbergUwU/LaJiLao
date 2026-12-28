// Dependency: implementation of gemm declarations in glimmer_internal.hpp
// consumed by glimmer_model.cpp and glimmer_dflash.cpp.
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sstream>
#include <string>

// 优化版 Q4_K x Q8_1 批量 GEMM（Turing INT8 Tensor Core，sm_75）。
// Optimized Q4_K x Q8_1 batched GEMM (Turing INT8 Tensor Core, sm_75).
//
// Only sm_75-legal primitives are used: mma.sync.aligned.m8n8k16 (s8 s8 s32),
// __dp4a, __shfl_*, __ldg, half conversion.
// Explicitly NO cp.async / TMA / BF16 / TF32 / FP8 / wgmma / __reduce_add_sync.

namespace tc_gemm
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

#define TC_GEMM_CUDA_CHECK(expr, op, device, bytes)                                                          \
    do                                                                                                      \
    {                                                                                                       \
        const cudaError_t tc_gemm_err_ = (expr);                                                             \
        if (tc_gemm_err_ != cudaSuccess)                                                                     \
            throw_cuda_error(tc_gemm_err_, #expr, (op), (device), (bytes), __FILE__, __LINE__);             \
    } while (0)

        // Sets `device` for the duration of an API call and restores the caller's
        // previous device on exit.
        class DeviceGuard
        {
        public:
            DeviceGuard(int device, const char *op, std::size_t bytes)
                : device_(device), previous_(-1), changed_(false)
            {
                int prev = -1;
                TC_GEMM_CUDA_CHECK(cudaGetDevice(&prev), op, device_, bytes);
                previous_ = prev;
                if (prev != device_)
                {
                    TC_GEMM_CUDA_CHECK(cudaSetDevice(device_), op, device_, bytes);
                    changed_ = true;
                }
            }

            ~DeviceGuard() noexcept
            {
                if (changed_)
                    (void)cudaSetDevice(previous_);
            }

            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;

        private:
            int device_;
            int previous_;
            bool changed_;
        };

        // 36-byte Q8_1 block, 4-byte aligned. `ds.x` = d, `ds.y` = s (ignored).
        struct __align__(4) Q81Block
        {
            __half2 ds;
            int8_t qs[32];
        };
        static_assert(sizeof(Q81Block) == kQ81BlockBytes, "Q8_1 block must be 36 bytes");
        static_assert(alignof(Q81Block) == kQ81BlockAlignment, "Q8_1 block must be 4-byte aligned");

#include "glimmer_gemm_mmq.cuh"

        // -----------------------------------------------------------------
        // Turing sm_75 INT8 Tensor Core primitives (m8n8k16)
        // -----------------------------------------------------------------
        __device__ __forceinline__ void mma_s8_m8n8k16(int32_t d[2], uint32_t a, uint32_t b)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int32_t c0 = d[0];
            const int32_t c1 = d[1];
            int32_t o0, o1;
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1}, {%2}, {%3}, {%4, %5};"
                : "=r"(o0), "=r"(o1)
                : "r"(a), "r"(b), "r"(c0), "r"(c1));
            d[0] = o0;
            d[1] = o1;
#else
            (void)a;
            (void)b;
            d[0] = d[1] = 0;
#endif
        }

        // Exact 4x m8n8k16 emulation of m16n8k32 (row-major A, col-major B).
        __device__ __forceinline__ void mma_s8_m16n8k32(
            int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
            uint32_t b0, uint32_t b1)
        {
            int32_t d01[2] = {d[0], d[1]};
            int32_t d23[2] = {d[2], d[3]};
            mma_s8_m8n8k16(d01, a0, b0);
            mma_s8_m8n8k16(d01, a2, b1);
            mma_s8_m8n8k16(d23, a1, b0);
            mma_s8_m8n8k16(d23, a3, b1);
            d[0] = d01[0];
            d[1] = d01[1];
            d[2] = d23[0];
            d[3] = d23[1];
        }

        // Decode two adjacent Q4_K sub-block scales/mins (2j and 2j+1) from a
        // staged 16-byte block header (d, dmin, scales[12]).
        __device__ __forceinline__ void decode_k4_pair(const uint4 &h, int j,
                                                        uint32_t sh_lo, uint32_t sh_hi,
                                                        float &s_lo, float &m_lo,
                                                        float &s_hi, float &m_hi)
        {
            if (j < 2)
            {
                s_lo = static_cast<float>((h.y >> sh_lo) & 63u);
                m_lo = static_cast<float>((h.z >> sh_lo) & 63u);
                s_hi = static_cast<float>((h.y >> sh_hi) & 63u);
                m_hi = static_cast<float>((h.z >> sh_hi) & 63u);
            }
            else
            {
                s_lo = static_cast<float>(((h.w >> sh_lo) & 0xFu) |
                                          (((h.y >> (sh_lo + 6)) & 3u) << 4));
                m_lo = static_cast<float>(((h.w >> (sh_lo + 4)) & 0xFu) |
                                          (((h.z >> (sh_lo + 6)) & 3u) << 4));
                s_hi = static_cast<float>(((h.w >> sh_hi) & 0xFu) |
                                          (((h.y >> (sh_hi + 6)) & 3u) << 4));
                m_hi = static_cast<float>(((h.w >> (sh_hi + 4)) & 0xFu) |
                                          (((h.z >> (sh_hi + 6)) & 3u) << 4));
            }
        }

        // Shared activation staging helper layout:
        //   xq[slot][b][half][token][4 words]
        // For a warp handling sub-block b, token g reads a 4-byte word per
        // tig lane: bank = (4*g + tig) % 32, unique across the warp -> zero
        // bank conflicts without padding.

        // -----------------------------------------------------------------
        // Q4_K x Q8_1 Tensor Core GEMM kernel
        //   BM = 16 rows / CTA, BN = NTILES * 8 tokens / CTA, 256 threads.
        //   8 warps each own one 32-value sub-block of every 256-value chunk.
        // -----------------------------------------------------------------
        template <int NTILES, bool VEC16>
        __global__ void __launch_bounds__(256)
            gemm_q4k_q8_1_kernel(const uint8_t *__restrict__ weights,
                                 const Q81Block *__restrict__ xq,
                                 float *__restrict__ y,
                                 int K, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int BN = NTILES * 8;
            const int t_base = static_cast<int>(blockIdx.y) * BN;
            const int t_rem = T - t_base;
            if (t_rem <= 0)
                return;
            const int T_cur = (t_rem < BN) ? t_rem : BN;

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;      // 0..7 = sub-block b within chunk
            const int lane = tid & 31;
            const int g = lane >> 2;        // 0..7
            const int tig = lane & 3;       // 0..3

            const int m0 = static_cast<int>(blockIdx.x) * 16;
            const int r0 = m0 + g;
            const int r1 = r0 + 8;
            const bool v0 = r0 < N;
            const bool v1 = r1 < N;
            (void)v0;
            (void)v1; // invalid rows are zero-staged

            const int chunks = K >> 8;
            const int nb32 = K >> 5;
            const std::size_t rbytes = static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
            const Q81Block *const xq_tile = xq + static_cast<std::size_t>(t_base) * nb32;
            float *const y_tile = y + static_cast<std::size_t>(t_base) * N;

            __shared__ alignas(16) uint8_t sw[2][16][144];
            __shared__ union {
                struct {
                    // Raw Q8_1 chunk bytes, 288 B = 72 words per token, padded
                    // to 76 words (304 B) so compute reads are bank-conflict free.
                    alignas(16) uint32_t raw[2][BN][76];
                } act;
                float red[8][BN][17];
            } u;

            // Weight staging: 16 rows x 9 segments of 16 bytes = 144 threads.
            const int w_row = tid >> 4; // 0..15
            const int w_seg = tid & 15; // 0..15 (0..8 active)
            const bool w_ok = (m0 + w_row) < N;
            const uint8_t *const row_ptr =
                weights + static_cast<std::size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;

            auto stage_w = [&](int chunk, int slot) {
                if (w_seg < 9)
                {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (w_ok)
                        v = __ldg(reinterpret_cast<const uint4 *>(
                            row_ptr + static_cast<std::size_t>(chunk) * kQ4KBlockBytes +
                            w_seg * 16));
                    *reinterpret_cast<uint4 *>(&sw[slot][w_row][w_seg * 16]) = v;
                }
            };

            // Activation staging (non-vectorized fallback).
            auto stage_act = [&](int chunk, int slot) {
                if constexpr (!VEC16)
                {
                    constexpr int kWordsPerToken = 72; // 8 blocks * 36 B / 4
                    constexpr int total = BN * kWordsPerToken;
                    for (int f = tid; f < total; f += 256)
                    {
                        const int tk = f / kWordsPerToken;
                        const int w = f - tk * kWordsPerToken;
                        uint32_t v = 0u;
                        if (tk < T_cur)
                        {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(
                                xq_tile + static_cast<std::size_t>(tk) * nb32 + chunk * 8);
                            v = __ldg(src + w);
                        }
                        u.act.raw[slot][tk][w] = v;
                    }
                }
            };

            // Register-prefetched coalesced staging for the 16-byte aligned path.
            constexpr int kMaxPrefetch = VEC16 ? ((BN * 18 + 255) / 256) : 1;
            uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
            uint4 pf_a[kMaxPrefetch];
            auto prefetch_chunk = [&](int chunk) {
                if constexpr (VEC16)
                {
                    pf_w = make_uint4(0u, 0u, 0u, 0u);
                    if (w_seg < 9 && w_ok)
                        pf_w = __ldg(reinterpret_cast<const uint4 *>(
                            row_ptr + static_cast<std::size_t>(chunk) * kQ4KBlockBytes +
                            w_seg * 16));
#pragma unroll
                    for (int i = 0; i < kMaxPrefetch; ++i)
                    {
                        const int f = tid + i * 256;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (f < BN * 18)
                        {
                            const int tk = f / 18;
                            const int seg = f - tk * 18;
                            if (tk < T_cur)
                            {
                                const uint8_t *base = reinterpret_cast<const uint8_t *>(
                                    xq_tile + static_cast<std::size_t>(tk) * nb32 + chunk * 8);
                                v = __ldg(reinterpret_cast<const uint4 *>(base) + seg);
                            }
                        }
                        pf_a[i] = v;
                    }
                }
            };
            auto commit_chunk = [&](int slot) {
                if constexpr (VEC16)
                {
                    if (w_seg < 9)
                        *reinterpret_cast<uint4 *>(&sw[slot][w_row][w_seg * 16]) = pf_w;
#pragma unroll
                    for (int i = 0; i < kMaxPrefetch; ++i)
                    {
                        const int f = tid + i * 256;
                        if (f < BN * 18)
                        {
                            const int tk = f / 18;
                            const int seg = f - tk * 18;
                            *reinterpret_cast<uint4 *>(&u.act.raw[slot][tk][seg * 4]) = pf_a[i];
                        }
                    }
                }
            };

            if constexpr (VEC16)
            {
                prefetch_chunk(0);
                commit_chunk(0);
            }
            else
            {
                stage_w(0, 0);
                stage_act(0, 0);
            }
            __syncthreads();

            float acc[NTILES][4];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
            {
                acc[nt][0] = 0.0f;
                acc[nt][1] = 0.0f;
                acc[nt][2] = 0.0f;
                acc[nt][3] = 0.0f;
            }

            const int b = warp;
            const int j = b >> 1;
            const int hi = b & 1;

#pragma unroll 1
            for (int chunk = 0; chunk < chunks; ++chunk)
            {
                const int slot = chunk & 1;
                if (chunk + 1 < chunks)
                {
                    if constexpr (VEC16)
                        prefetch_chunk(chunk + 1);
                    else
                    {
                        stage_w(chunk + 1, slot ^ 1);
                        stage_act(chunk + 1, slot ^ 1);
                    }
                }

                const uint8_t *blk0 = &sw[slot][g][0];
                const uint8_t *blk1 = &sw[slot][g + 8][0];
                const uint4 h0 = *reinterpret_cast<const uint4 *>(blk0);
                const uint4 h1 = *reinterpret_cast<const uint4 *>(blk1);
                const half2 dm0 = *reinterpret_cast<const half2 *>(&h0.x);
                const half2 dm1 = *reinterpret_cast<const half2 *>(&h1.x);
                const uint32_t sh = static_cast<uint32_t>(b & 3) * 8u;
                float s0, mn0, s1, mn1;
                if (b < 4)
                {
                    s0 = static_cast<float>((h0.y >> sh) & 63u);
                    mn0 = static_cast<float>((h0.z >> sh) & 63u);
                    s1 = static_cast<float>((h1.y >> sh) & 63u);
                    mn1 = static_cast<float>((h1.z >> sh) & 63u);
                }
                else
                {
                    s0 = static_cast<float>(((h0.w >> sh) & 0xFu) |
                                            (((h0.y >> (sh + 6)) & 3u) << 4));
                    mn0 = static_cast<float>(((h0.w >> (sh + 4)) & 0xFu) |
                                             (((h0.z >> (sh + 6)) & 3u) << 4));
                    s1 = static_cast<float>(((h1.w >> sh) & 0xFu) |
                                            (((h1.y >> (sh + 6)) & 3u) << 4));
                    mn1 = static_cast<float>(((h1.w >> (sh + 4)) & 0xFu) |
                                             (((h1.z >> (sh + 6)) & 3u) << 4));
                }
                const float ds0 = __low2float(dm0) * s0;
                const float ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1;
                const float ms1 = __high2float(dm1) * mn1;

                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t *>(
                    blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t *>(
                    blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t *>(
                    blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t *>(
                    blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu)
                                        : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu)
                                        : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu)
                                        : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu)
                                        : (raw1_hi & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
                {
                    const int tg = nt * 8 + g;
                    const uint32_t *const arow = &u.act.raw[slot][tg][0];
                    const uint32_t b0 = arow[9 * b + 1 + tig];
                    const uint32_t b1 = arow[9 * b + 5 + tig];
                    const uint32_t hdr = arow[9 * b];
                    const float dx_g = __half2float(__ushort_as_half(
                        static_cast<unsigned short>(hdr & 0xFFFFu)));
                    int qsum = __dp4a(0x01010101, static_cast<int>(b0), 0);
                    qsum = __dp4a(0x01010101, static_cast<int>(b1), qsum);
                    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
                    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
                    const float xs_g = dx_g * static_cast<float>(qsum);
                    const int src0 = 8 * tig;
                    const int src1 = src0 + 4;
                    const float dx0 = __shfl_sync(0xffffffffu, dx_g, src0);
                    const float dx1 = __shfl_sync(0xffffffffu, dx_g, src1);
                    const float xs0 = __shfl_sync(0xffffffffu, xs_g, src0);
                    const float xs1 = __shfl_sync(0xffffffffu, xs_g, src1);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(ds0 * dx0, static_cast<float>(d[0]),
                                      fmaf(-ms0, xs0, acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * dx1, static_cast<float>(d[1]),
                                      fmaf(-ms0, xs1, acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * dx0, static_cast<float>(d[2]),
                                      fmaf(-ms1, xs0, acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * dx1, static_cast<float>(d[3]),
                                      fmaf(-ms1, xs1, acc[nt][3]));
                }
                if constexpr (VEC16)
                {
                    if (chunk + 1 < chunks)
                        commit_chunk(slot ^ 1);
                }
                __syncthreads();
            }

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
            {
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                u.red[warp][t0][g] = acc[nt][0];
                u.red[warp][t1][g] = acc[nt][1];
                u.red[warp][t0][8 + g] = acc[nt][2];
                u.red[warp][t1][8 + g] = acc[nt][3];
            }
            __syncthreads();

            for (int idx = tid; idx < T_cur * 16; idx += 256)
            {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                const int row = m0 + lr;
                if (row < N)
                {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        sum += u.red[k][tk][lr];
                    y_tile[static_cast<std::size_t>(tk) * N + row] = sum;
                }
            }
#else
            (void)weights;
            (void)xq;
            (void)y;
            (void)K;
            (void)N;
            (void)T;
#endif
        }

        // -----------------------------------------------------------------
        // Q4_K x Q8_1 Tensor Core GEMM kernel, BM = 32 rows per CTA.
        //   256 threads = 8 warps: 2 row tiles (16 rows each) x 4 sub-block
        //   pairs j (sub-blocks 2j and 2j+1 share the same raw nibble bytes).
        //   VEC16 path only (x_q8_1 16-byte aligned); halves activation
        //   staging traffic and weight header/raw shared loads per row.
        // -----------------------------------------------------------------

        template <int NTILES>
        __device__ __forceinline__ void gemm_q4k_q8_1_bm32_body(
            const uint8_t *__restrict__ weights, const Q81Block *__restrict__ xq,
            float *__restrict__ y, int K, int N, int T, int local_bx)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int BN = NTILES * 8;
            const int t_base = static_cast<int>(blockIdx.y) * BN;
            const int t_rem = T - t_base;
            if (t_rem <= 0)
                return;
            const int T_cur = (t_rem < BN) ? t_rem : BN;

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;

            const int m0 = local_bx * 32;
            const int m_tile = warp >> 2; // 0..1 (16-row tile)
            const int j = warp & 3;       // sub-block pair 0..3
            const int chunks = K >> 8;
            const int nb32 = K >> 5;
            const std::size_t rbytes = static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
            const Q81Block *const xq_tile = xq + static_cast<std::size_t>(t_base) * nb32;
            float *const y_tile = y + static_cast<std::size_t>(t_base) * N;

            __shared__ alignas(16) uint8_t sw[2][32][144];
            __shared__ union {
                struct {
                    alignas(16) uint32_t raw[2][BN][76];
                } act;
                float red[8][BN][17];
            } u;

            constexpr int kWLoadTotal = 32 * 9; // 32 rows x 9 x 16 B
            constexpr int kWLoadsMax = (kWLoadTotal + 255) / 256;
            constexpr int kALoadTotal = BN * 18;
            constexpr int kALoadsMax = (kALoadTotal + 255) / 256;

            uint4 pf_w[kWLoadsMax];
            uint4 pf_a[kALoadsMax];

            auto prefetch_chunk = [&](int chunk) {
#pragma unroll
                for (int i = 0; i < kWLoadsMax; ++i)
                {
                    const int f = tid + i * 256;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (f < kWLoadTotal)
                    {
                        const int r = f / 9;
                        const int seg = f - r * 9;
                        const int row = m0 + r;
                        if (row < N)
                            v = __ldg(reinterpret_cast<const uint4 *>(
                                weights + static_cast<std::size_t>(row) * rbytes +
                                static_cast<std::size_t>(chunk) * kQ4KBlockBytes +
                                seg * 16));
                    }
                    pf_w[i] = v;
                }
#pragma unroll
                for (int i = 0; i < kALoadsMax; ++i)
                {
                    const int f = tid + i * 256;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (f < kALoadTotal)
                    {
                        const int tk = f / 18;
                        const int seg = f - tk * 18;
                        if (tk < T_cur)
                        {
                            const uint8_t *base = reinterpret_cast<const uint8_t *>(
                                xq_tile + static_cast<std::size_t>(tk) * nb32 + chunk * 8);
                            v = __ldg(reinterpret_cast<const uint4 *>(base) + seg);
                        }
                    }
                    pf_a[i] = v;
                }
            };
            auto commit_chunk = [&](int slot) {
#pragma unroll
                for (int i = 0; i < kWLoadsMax; ++i)
                {
                    const int f = tid + i * 256;
                    if (f < kWLoadTotal)
                    {
                        const int r = f / 9;
                        const int seg = f - r * 9;
                        *reinterpret_cast<uint4 *>(&sw[slot][r][seg * 16]) = pf_w[i];
                    }
                }
#pragma unroll
                for (int i = 0; i < kALoadsMax; ++i)
                {
                    const int f = tid + i * 256;
                    if (f < kALoadTotal)
                    {
                        const int tk = f / 18;
                        const int seg = f - tk * 18;
                        *reinterpret_cast<uint4 *>(&u.act.raw[slot][tk][seg * 4]) = pf_a[i];
                    }
                }
            };

            prefetch_chunk(0);
            commit_chunk(0);
            __syncthreads();

            float acc[NTILES][4];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
            {
                acc[nt][0] = 0.0f;
                acc[nt][1] = 0.0f;
                acc[nt][2] = 0.0f;
                acc[nt][3] = 0.0f;
            }

            const int b_lo = 2 * j;
            const int b_hi = b_lo + 1;
            const uint32_t sh_lo = static_cast<uint32_t>(b_lo & 3) * 8u;
            const uint32_t sh_hi = static_cast<uint32_t>(b_hi & 3) * 8u;
            const int r0g = m_tile * 16 + g;
            const int r1g = r0g + 8;

#pragma unroll 1
            for (int chunk = 0; chunk < chunks; ++chunk)
            {
                const int slot = chunk & 1;
                if (chunk + 1 < chunks)
                    prefetch_chunk(chunk + 1);

                const uint8_t *blk0 = &sw[slot][r0g][0];
                const uint8_t *blk1 = &sw[slot][r1g][0];
                const uint4 h0 = *reinterpret_cast<const uint4 *>(blk0);
                const uint4 h1 = *reinterpret_cast<const uint4 *>(blk1);
                const half2 dm0 = *reinterpret_cast<const half2 *>(&h0.x);
                const half2 dm1 = *reinterpret_cast<const half2 *>(&h1.x);
                float s0_lo, mn0_lo, s0_hi, mn0_hi;
                float s1_lo, mn1_lo, s1_hi, mn1_hi;
                decode_k4_pair(h0, j, sh_lo, sh_hi, s0_lo, mn0_lo, s0_hi, mn0_hi);
                decode_k4_pair(h1, j, sh_lo, sh_hi, s1_lo, mn1_lo, s1_hi, mn1_hi);
                const float d0 = __low2float(dm0);
                const float dmin0 = __high2float(dm0);
                const float d1 = __low2float(dm1);
                const float dmin1 = __high2float(dm1);
                const float ds0_pair[2] = {d0 * s0_lo, d0 * s0_hi};
                const float ms0_pair[2] = {dmin0 * mn0_lo, dmin0 * mn0_hi};
                const float ds1_pair[2] = {d1 * s1_lo, d1 * s1_hi};
                const float ms1_pair[2] = {dmin1 * mn1_lo, dmin1 * mn1_hi};

                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t *>(
                    blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t *>(
                    blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t *>(
                    blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t *>(
                    blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t afrag[2][4] = {
                    {raw0_lo & 0x0F0F0F0Fu, raw1_lo & 0x0F0F0F0Fu,
                     raw0_hi & 0x0F0F0F0Fu, raw1_hi & 0x0F0F0F0Fu},
                    {(raw0_lo >> 4) & 0x0F0F0F0Fu, (raw1_lo >> 4) & 0x0F0F0F0Fu,
                     (raw0_hi >> 4) & 0x0F0F0F0Fu, (raw1_hi >> 4) & 0x0F0F0F0Fu},
                };

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
                {
                    const int tg = nt * 8 + g;
                    const uint32_t *const arow = &u.act.raw[slot][tg][0];
#pragma unroll
                    for (int sbi = 0; sbi < 2; ++sbi)
                    {
                        const int sb = 2 * j + sbi;
                        const uint32_t b0 = arow[9 * sb + 1 + tig];
                        const uint32_t b1 = arow[9 * sb + 5 + tig];
                        const uint32_t hdr = arow[9 * sb];
                        const float dx_g = __half2float(__ushort_as_half(
                            static_cast<unsigned short>(hdr & 0xFFFFu)));
                        int qsum = __dp4a(0x01010101, static_cast<int>(b0), 0);
                        qsum = __dp4a(0x01010101, static_cast<int>(b1), qsum);
                        qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
                        qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
                        const float xs_g = dx_g * static_cast<float>(qsum);
                        const int src0 = 8 * tig;
                        const int src1 = src0 + 4;
                        const float dx0 = __shfl_sync(0xffffffffu, dx_g, src0);
                        const float dx1 = __shfl_sync(0xffffffffu, dx_g, src1);
                        const float xs0 = __shfl_sync(0xffffffffu, xs_g, src0);
                        const float xs1 = __shfl_sync(0xffffffffu, xs_g, src1);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, afrag[sbi][0], afrag[sbi][1],
                                        afrag[sbi][2], afrag[sbi][3], b0, b1);
                        const float dsl0 = ds0_pair[sbi];
                        const float msl0 = ms0_pair[sbi];
                        const float dsl1 = ds1_pair[sbi];
                        const float msl1 = ms1_pair[sbi];
                        acc[nt][0] = fmaf(dsl0 * dx0, static_cast<float>(d[0]),
                                          fmaf(-msl0, xs0, acc[nt][0]));
                        acc[nt][1] = fmaf(dsl0 * dx1, static_cast<float>(d[1]),
                                          fmaf(-msl0, xs1, acc[nt][1]));
                        acc[nt][2] = fmaf(dsl1 * dx0, static_cast<float>(d[2]),
                                          fmaf(-msl1, xs0, acc[nt][2]));
                        acc[nt][3] = fmaf(dsl1 * dx1, static_cast<float>(d[3]),
                                          fmaf(-msl1, xs1, acc[nt][3]));
                    }
                }

                if (chunk + 1 < chunks)
                    commit_chunk(slot ^ 1);
                __syncthreads();
            }

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
            {
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                u.red[warp][t0][g] = acc[nt][0];
                u.red[warp][t1][g] = acc[nt][1];
                u.red[warp][t0][8 + g] = acc[nt][2];
                u.red[warp][t1][8 + g] = acc[nt][3];
            }
            __syncthreads();

            for (int idx = tid; idx < T_cur * 32; idx += 256)
            {
                const int tk = idx >> 5;
                const int lr = idx & 31;
                const int row = m0 + lr;
                if (row < N)
                {
                    const int mt = lr >> 4;
                    const int lrow = lr & 15;
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        sum += u.red[mt * 4 + k][tk][lrow];
                    y_tile[static_cast<std::size_t>(tk) * N + row] = sum;
                }
            }
#else
            (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)local_bx;
#endif
        }

        template <int NTILES, int MINB>
        __global__ void __launch_bounds__(256, MINB)
            gemm_q4k_q8_1_bm32_kernel(const uint8_t *__restrict__ weights,
                                      const Q81Block *__restrict__ xq,
                                      float *__restrict__ y,
                                      int K, int N, int T)
        {
            gemm_q4k_q8_1_bm32_body<NTILES>(weights, xq, y, K, N, T,
                                            static_cast<int>(blockIdx.x));
        }

        template <int NTILES, int MINB>
        __global__ void __launch_bounds__(256, MINB)
            gemm_q4k_q8_1_bm32_multi_kernel(
                const uint8_t *__restrict__ w0, float *__restrict__ y0, int n0,
                const uint8_t *__restrict__ w1, float *__restrict__ y1, int n1,
                const uint8_t *__restrict__ w2, float *__restrict__ y2, int n2,
                const uint8_t *__restrict__ w3, float *__restrict__ y3, int n3,
                int b1, int b2, int b3, int nseg, int K, int T,
                const Q81Block *__restrict__ xq)
        {
            const int bids = static_cast<int>(blockIdx.x);
            const uint8_t *weights;
            float *y;
            int N;
            int local_bx;
            if (nseg <= 1 || bids < b1)
            {
                weights = w0; y = y0; N = n0; local_bx = bids;
            }
            else if (nseg <= 2 || bids < b2)
            {
                weights = w1; y = y1; N = n1; local_bx = bids - b1;
            }
            else if (bids < b3)
            {
                weights = w2; y = y2; N = n2; local_bx = bids - b2;
            }
            else
            {
                weights = w3; y = y3; N = n3; local_bx = bids - b3;
            }
            gemm_q4k_q8_1_bm32_body<NTILES>(weights, xq, y, K, N, T, local_bx);
        }

        // 仅用于小 batch（T <= 8）的 32 行分块 GEMM；T >= 9 走 MMQ 路径。
        // Tile-32 GEMM for small batches (T <= 8) only; T >= 9 uses the MMQ path.
        struct Bm32MultiArgs
        {
            const uint8_t *w[4];
            float *y[4];
            int n[4];
            int block_start[5];
            int nseg;
            int K;
            int T;
        };

        void launch_q4k_bm32_multi(const Bm32MultiArgs &a, const Q81Block *xq,
                                   cudaStream_t stream)
        {
            const int gx = a.block_start[a.nseg];
            if (a.T <= 8)
            {
                const unsigned gy = static_cast<unsigned>((a.T + 7) / 8);
                gemm_q4k_q8_1_bm32_multi_kernel<1, 4><<<dim3(gx, gy), 256, 0, stream>>>(
                    a.w[0], a.y[0], a.n[0], a.w[1], a.y[1], a.n[1],
                    a.w[2], a.y[2], a.n[2], a.w[3], a.y[3], a.n[3],
                    a.block_start[1], a.block_start[2], a.block_start[3], a.nseg,
                    a.K, a.T, xq);
            }
            else
            {
                const unsigned gy = static_cast<unsigned>((a.T + 15) / 16);
                gemm_q4k_q8_1_bm32_multi_kernel<2, 4><<<dim3(gx, gy), 256, 0, stream>>>(
                    a.w[0], a.y[0], a.n[0], a.w[1], a.y[1], a.n[1],
                    a.w[2], a.y[2], a.n[2], a.w[3], a.y[3], a.n[3],
                    a.block_start[1], a.block_start[2], a.block_start[3], a.nseg,
                    a.K, a.T, xq);
            }
        }

        void launch_q4k_bm32(const uint8_t *w, const Q81Block *xq, float *y, int K, int N,
                             int T, cudaStream_t stream)
        {
            const unsigned gx = static_cast<unsigned>((N + 31) / 32);
            gemm_q4k_q8_1_bm32_kernel<1, 4><<<dim3(gx, 1), 256, 0, stream>>>(w, xq, y, K, N, T);
        }


        template <bool VEC16>
        void launch_q4k_impl(const uint8_t *w, const Q81Block *xq, float *y, int K, int N,
                             int T, cudaStream_t stream)
        {
            const unsigned gx = static_cast<unsigned>((N + 15) / 16);
            if (T <= 8)
                gemm_q4k_q8_1_kernel<1, VEC16><<<dim3(gx, 1), 256, 0, stream>>>(w, xq, y, K, N, T);
            else if (T <= 16)
                gemm_q4k_q8_1_kernel<2, VEC16><<<dim3(gx, 1), 256, 0, stream>>>(w, xq, y, K, N, T);
            else if (T <= 32)
                gemm_q4k_q8_1_kernel<4, VEC16><<<dim3(gx, 1), 256, 0, stream>>>(w, xq, y, K, N, T);
            else
            {
                const unsigned gy = static_cast<unsigned>((T + 63) / 64);
                gemm_q4k_q8_1_kernel<8, VEC16><<<dim3(gx, gy), 256, 0, stream>>>(w, xq, y, K, N, T);
            }
        }

        void launch_q4k(const uint8_t *w, const Q81Block *xq, float *y, int K, int N,
                        int T, int device_id, cudaStream_t stream, const char *op)
        {
            if ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0u)
            {
                if (T >= 32)
                {
                    if (T <= 32)
                        launch_q4k_mmq<128, 32>(w, xq, y, K, N, T, device_id, stream, op);
                    else
                        launch_q4k_mmq<128, 64>(w, xq, y, K, N, T, device_id, stream, op);
                }
                else if (T >= 9 && T <= 16)
                {
                    const unsigned gx = static_cast<unsigned>((N + 31) / 32);
                    const unsigned gy = static_cast<unsigned>((T + 15) / 16);
                    gemm_q4k_q8_1_bm32_kernel<2, 4><<<dim3(gx, gy), 256, 0, stream>>>(
                        w, xq, y, K, N, T);
                }
                else if (T >= 9)
                    launch_q4k_mmq<128, 16>(w, xq, y, K, N, T, device_id, stream, op);
                else
                    launch_q4k_bm32(w, xq, y, K, N, T, stream);
            }
            else
                launch_q4k_impl<false>(w, xq, y, K, N, T, stream);
        }

        // Packed path is defined for all MMQ token buckets (T >= 9).
        void launch_q4k_packed(const uint8_t *w, const int *x_packed, float *y, int K,
                               int N, int T, int device_id, cudaStream_t stream,
                               const char *op)
        {
            if (T <= 16)
                launch_q4k_mmq_packed<128, 16>(w, x_packed, y, K, N, T, device_id,
                                               stream, op);
            else if (T <= 32)
                launch_q4k_mmq_packed<128, 32>(w, x_packed, y, K, N, T, device_id,
                                               stream, op);
            else
                launch_q4k_mmq_packed<128, 64>(w, x_packed, y, K, N, T, device_id,
                                               stream, op);
        }

    } // namespace

    void gemm_q4k_q8_1(const void *weights, const void *x_q8_1, float *y_f32,
                       int K, int N, int T, int device_id, cudaStream_t stream)
    {
        if (weights == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1: weights is null");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1: x_q8_1 is null");
        if (y_f32 == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1: y_f32 is null");
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (N <= 0)
            throw std::invalid_argument("gemm_q4k_q8_1: N must be positive (got N=" +
                                        std::to_string(N) + ")");
        if (T < 1 || T > kMaxT)
            throw std::invalid_argument(
                "gemm_q4k_q8_1: T must be in [1, " + std::to_string(kMaxT) +
                "] (got T=" + std::to_string(T) + ")");
        if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0)
            throw std::invalid_argument("gemm_q4k_q8_1: weights must be 16-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument("gemm_q4k_q8_1: x_q8_1 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(y_f32) & 3u) != 0)
            throw std::invalid_argument("gemm_q4k_q8_1: y_f32 must be 4-byte aligned");

        const int chunks = K / kQ4KBlockWeights;
        const std::size_t weight_bytes =
            static_cast<std::size_t>(N) * static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
        const std::size_t act_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K / kQ81BlockWeights) *
            kQ81BlockBytes;
        const std::size_t out_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * sizeof(float);

        const std::string launch_op =
            "gemm_q4k_q8_1 kernel launch [K=" + std::to_string(K) + " N=" +
            std::to_string(N) + " T=" + std::to_string(T) + "]";

        DeviceGuard guard(device_id, "gemm_q4k_q8_1", weight_bytes);
        launch_q4k(static_cast<const uint8_t *>(weights),
                   static_cast<const Q81Block *>(x_q8_1), y_f32, K, N, T, device_id,
                   stream, launch_op.c_str());
        TC_GEMM_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                           std::max(weight_bytes, std::max(act_bytes, out_bytes)));
    }

    std::size_t q8_1_mmq_packed_bytes(int K, int T)
    {
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "q8_1_mmq_packed_bytes: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (T < 1 || T > kMaxT)
            throw std::invalid_argument(
                "q8_1_mmq_packed_bytes: T must be in [1, " + std::to_string(kMaxT) +
                "] (got T=" + std::to_string(T) + ")");
        return static_cast<std::size_t>(T) * static_cast<std::size_t>(K >> 7) * 40u *
               sizeof(int);
    }

    void prepack_q8_1_mmq(const void *x_q8_1, void *packed, int K, int T,
                          int device_id, cudaStream_t stream)
    {
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("prepack_q8_1_mmq: x_q8_1 is null");
        if (packed == nullptr)
            throw std::invalid_argument("prepack_q8_1_mmq: packed is null");
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "prepack_q8_1_mmq: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (T < 1 || T > kMaxT)
            throw std::invalid_argument(
                "prepack_q8_1_mmq: T must be in [1, " + std::to_string(kMaxT) +
                "] (got T=" + std::to_string(T) + ")");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument(
                "prepack_q8_1_mmq: x_q8_1 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(packed) & 15u) != 0)
            throw std::invalid_argument(
                "prepack_q8_1_mmq: packed must be 16-byte aligned");

        const std::size_t act_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K / kQ81BlockWeights) *
            kQ81BlockBytes;
        const std::size_t packed_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K >> 7) * 40u *
            sizeof(int);
        const std::string launch_op = "prepack_q8_1_mmq kernel launch [K=" +
                                      std::to_string(K) + " T=" + std::to_string(T) + "]";

        DeviceGuard guard(device_id, "prepack_q8_1_mmq", act_bytes);
        launch_mmq_prepack_kernel(static_cast<const Q81Block *>(x_q8_1),
                                  static_cast<int *>(packed), K, T, stream);
        TC_GEMM_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                           std::max(act_bytes, packed_bytes));
    }

    void gemm_q4k_q8_1_multi(const GemmQ4KSegment *segments, int num_segments,
                             const void *x_q8_1, int T, int device_id, cudaStream_t stream)
    {
        if (segments == nullptr || num_segments <= 0 || num_segments > 4)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_multi: num_segments must be in [1,4]");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1_multi: x_q8_1 is null");
        if (T <= 0)
            throw std::invalid_argument("gemm_q4k_q8_1_multi: T must be positive");
        const int K = segments[0].K;
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_multi: K must be a positive multiple of 256");
        const bool aligned16 =
            (reinterpret_cast<uintptr_t>(x_q8_1) & 15u) == 0u;
        if (!aligned16 || T > 16)
        {
            for (int i = 0; i < num_segments; ++i)
                gemm_q4k_q8_1(segments[i].weights, x_q8_1, segments[i].y, segments[i].K,
                              segments[i].N, T, device_id, stream);
            return;
        }
        Bm32MultiArgs args{};
        args.nseg = num_segments;
        args.K = K;
        args.T = T;
        args.block_start[0] = 0;
        std::size_t total_weight_bytes = 0;
        for (int i = 0; i < num_segments; ++i)
        {
            const auto &seg = segments[i];
            if (seg.K != K)
                throw std::invalid_argument(
                    "gemm_q4k_q8_1_multi: all segments must have the same K");
            if (seg.weights == nullptr || seg.y == nullptr || seg.N <= 0)
                throw std::invalid_argument(
                    "gemm_q4k_q8_1_multi: invalid weight/output/N");
            if ((reinterpret_cast<uintptr_t>(seg.weights) & 15u) != 0u)
                throw std::invalid_argument(
                    "gemm_q4k_q8_1_multi: weights must be 16-byte aligned");
            if ((reinterpret_cast<uintptr_t>(seg.y) & 3u) != 0u)
                throw std::invalid_argument(
                    "gemm_q4k_q8_1_multi: y must be 4-byte aligned");
            args.w[i] = static_cast<const uint8_t *>(seg.weights);
            args.y[i] = seg.y;
            args.n[i] = seg.N;
            args.block_start[i + 1] = args.block_start[i] + (seg.N + 31) / 32;
            total_weight_bytes += static_cast<std::size_t>(seg.N) * (K / kQ4KBlockWeights) *
                                  kQ4KBlockBytes;
        }
        if (total_weight_bytes == 0)
            return;
        const std::string launch_op = "gemm_q4k_q8_1_multi kernel launch";
        DeviceGuard guard(device_id, "gemm_q4k_q8_1_multi", total_weight_bytes);
        launch_q4k_bm32_multi(args, static_cast<const Q81Block *>(x_q8_1), stream);
        TC_GEMM_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                           total_weight_bytes);
    }

    void gemm_q4k_q8_1_packed(const void *weights, const void *x_packed, float *y_f32,
                              int K, int N, int T, int device_id, cudaStream_t stream)
    {
        if (weights == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1_packed: weights is null");
        if (x_packed == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1_packed: x_packed is null");
        if (y_f32 == nullptr)
            throw std::invalid_argument("gemm_q4k_q8_1_packed: y_f32 is null");
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (N <= 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: N must be positive (got N=" +
                std::to_string(N) + ")");
        if (T < 9 || T > kMaxT)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: T must be in [9, " + std::to_string(kMaxT) +
                "] (got T=" + std::to_string(T) + ")");
        if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: weights must be 16-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(x_packed) & 15u) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: x_packed must be 16-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(y_f32) & 3u) != 0)
            throw std::invalid_argument(
                "gemm_q4k_q8_1_packed: y_f32 must be 4-byte aligned");

        const int chunks = K / kQ4KBlockWeights;
        const std::size_t weight_bytes =
            static_cast<std::size_t>(N) * static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
        const std::size_t packed_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K >> 7) * 40u *
            sizeof(int);
        const std::size_t out_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * sizeof(float);
        const std::string launch_op =
            "gemm_q4k_q8_1_packed kernel launch [K=" + std::to_string(K) + " N=" +
            std::to_string(N) + " T=" + std::to_string(T) + "]";

        DeviceGuard guard(device_id, "gemm_q4k_q8_1_packed", weight_bytes);
        launch_q4k_packed(static_cast<const uint8_t *>(weights),
                          static_cast<const int *>(x_packed), y_f32, K, N, T,
                          device_id, stream, launch_op.c_str());
        TC_GEMM_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                           std::max(weight_bytes, std::max(packed_bytes, out_bytes)));
    }


} // namespace tc_gemm