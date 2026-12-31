// Shared Turing sm_75 device helpers for common kernels.
// No cp.async/TMA/BF16 math/TF32/FP8.
#pragma once

#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_kquant.hpp"

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <sstream>
#include <stdexcept>
#include <string>

namespace lajilao::models::minicpm_o::kernels
{
    using Q81 = Q81Block;
    constexpr int kBatchB = 16;
    constexpr int kDecodeAttnSplit = 128;
    constexpr int kDecodeAttnSplitBatch = 64;

[[noreturn]] inline void fail_cuda(cudaError_t err, const char *expr, const char *op, int device,
                            const char *file, int line)
{
    std::ostringstream msg;
    msg << "Cuda error in " << op << " (device=" << device << ", expr='" << expr
        << "', " << file << ':' << line << "): " << cudaGetErrorString(err);
    throw std::runtime_error(msg.str());
}

#define COMMON_CUDA_CHECK(expr, op, device)                                                              \
    do                                                                                             \
    {                                                                                              \
const cudaError_t _q4_err = (expr);                                                        \
if (_q4_err != cudaSuccess)                                                                \
    fail_cuda(_q4_err, #expr, (op), (device), __FILE__, __LINE__);                         \
    } while (0)

class DeviceGuard
{
public:
    DeviceGuard(int device, const char *op)
    {
        int prev = -1;
        COMMON_CUDA_CHECK(cudaGetDevice(&prev), op, device);
        prev_ = prev;
        if (prev != device)
        {
            COMMON_CUDA_CHECK(cudaSetDevice(device), op, device);
            changed_ = true;
        }
    }
    ~DeviceGuard()
    {
        if (changed_)
            (void)cudaSetDevice(prev_);
    }
    DeviceGuard(const DeviceGuard &) = delete;
    DeviceGuard &operator=(const DeviceGuard &) = delete;

private:
    int prev_ = -1;
    bool changed_ = false;
};

__device__ __forceinline__ float half_bits_to_float(uint16_t bits)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __half2float(__ushort_as_half(bits));
#else
    return 0.0f;
#endif
}

__device__ __forceinline__ uint16_t float_to_half_bits(float x)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __half_as_ushort(__float2half(x));
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t load_u32_unaligned2(const uint8_t *p)
{
    const uint32_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return lo | (hi << 16);
}

__device__ __forceinline__ int dp4a_u4(const uint4 &w, const uint4 &a, int acc)
{
    acc = __dp4a(static_cast<int>(w.x), static_cast<int>(a.x), acc);
    acc = __dp4a(static_cast<int>(w.y), static_cast<int>(a.y), acc);
    acc = __dp4a(static_cast<int>(w.z), static_cast<int>(a.z), acc);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(a.w), acc);
}

__device__ __forceinline__ int dp4a_pair(const uint4 &w0, const uint4 &w1, const uint4 &a0,
                                         const uint4 &a1, int acc = 0)
{
    return dp4a_u4(w1, a1, dp4a_u4(w0, a0, acc));
}

__device__ __forceinline__ int dp4a_abs_pair(const uint4 &a0, const uint4 &a1)
{
    const uint4 ones = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u);
    return dp4a_pair(ones, ones, a0, a1);
}

// Decode the Q4_K 6-bit scale/min pair for sub-block `sb` from a block header.
__device__ __forceinline__ void q4k_decode_scales(const uint4 &header, int sb, unsigned &sc,
                                                  unsigned &mn)
{
    const int shift = 8 * (sb & 3);
    const unsigned a = header.y >> shift;
    const unsigned b = header.z >> shift;
    const unsigned c = header.w >> shift;
    sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
    mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
}

__device__ __forceinline__ float warp_sum(float v)
{
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v)
{
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float sigmoidf_dev(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void write_q8_block_from_warp(float v, int lane, Q81Block *dst)
{
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f;
    if (d > 65504.0f)
        d = 65504.0f;
    const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
    int8_t q = 0;
    if (amax > 0.0f)
    {
        float qf = rintf(v * inv_d);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        q = static_cast<int8_t>(qf);
    }
    dst->qs[lane] = q;
    const float sum = warp_sum(static_cast<float>(q));
    if (lane == 0)
    {
        dst->d = float_to_half_bits(d);
        const float s = d * sum;
        dst->s = float_to_half_bits(fminf(fmaxf(s, -65504.0f), 65504.0f));
    }
}

// Writes a 32-value split Q8 block: int8 quants contiguous, fp16 scale.
__device__ __forceinline__ void write_split_block_from_warp(float v, int lane, int8_t *dst_q,
                                                             uint16_t *dst_d)
{
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f;
    if (d > 65504.0f)
        d = 65504.0f;
    const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
    int8_t q = 0;
    if (amax > 0.0f)
    {
        float qf = rintf(v * inv_d);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        q = static_cast<int8_t>(qf);
    }
    dst_q[lane] = q;
    if (lane == 0)
        *dst_d = float_to_half_bits(d);
}

// Fused allreduce(h) + residual update + grouped RMSNorm + split Q8.
// grid = hc blocks (one per stream), block = 256 threads.
__device__ __forceinline__ void wait_peer_flag(const int32_t *peer_flag,
                                               const int32_t *epoch)
{
    if (peer_flag == nullptr)
        return;
    if (threadIdx.x == 0)
    {
        volatile int32_t *f = const_cast<volatile int32_t *>(peer_flag);
        while (*f < *epoch)
        {
        }
        __threadfence_system();
    }
    __syncthreads();
}

__device__ __forceinline__ float load_peer_f32(const float *p)
{
    return __ldcv(p);
}

__device__ __forceinline__ void mma_s8_m8n8k16_pair(int32_t (&d)[2], uint32_t a0,
                                                     uint32_t b0)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
#else
    (void)d; (void)a0; (void)b0;
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t b0)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    mma_s8_m8n8k16_pair(*reinterpret_cast<int32_t(*)[2]>(&d[0]), a0, b0);
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    (void)d; (void)a0; (void)a1; (void)b0;
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0,
                                                uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

struct Q4KBlockDot
{
    float scale;
    float bias;
    int dot;
    int dsum;
};

// Direct-load Q4_K sub-block dot: every lane reads the shared 16-byte header and
// its sub-block pair's 32-byte qs region (no warp shuffles). Layout matches the
// packed Q4_K row format used by the dense Q4 decode buffers.
__device__ __forceinline__ Q4KBlockDot q4k_block_dot_direct(const uint8_t *blk, int sb,
                                                            const int8_t *act, float d8)
{
    const uint4 header = __ldg(reinterpret_cast<const uint4 *>(blk));
    const unsigned dm = header.x;
    unsigned sc, mn;
    q4k_decode_scales(header, sb, sc, mn);
    const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
    const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
    const uint4 qpacked = __ldg(reinterpret_cast<const uint4 *>(blk) + 1 + sb);
    const unsigned words[4] = {qpacked.x, qpacked.y, qpacked.z, qpacked.w};
    const uint4 *ap = reinterpret_cast<const uint4 *>(act);
    const uint4 a0 = *ap;
    const uint4 a1 = *(ap + 1);
    const unsigned actw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    int dot = 0, dsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const unsigned qlo = words[i] & 0x0f0f0f0fu;
        const unsigned qhi = (words[i] >> 4) & 0x0f0f0f0fu;
        const int av0 = static_cast<int>(actw[i]);
        const int av1 = static_cast<int>(actw[i + 4]);
        dot = __dp4a(static_cast<int>(qlo), av0, dot);
        dot = __dp4a(static_cast<int>(qhi), av1, dot);
        dsum = __dp4a(0x01010101, av0, dsum);
        dsum = __dp4a(0x01010101, av1, dsum);
    }
    const float scale = d_w * static_cast<float>(sc);
    const float bias = -dmin * static_cast<float>(mn);
    (void)d8;
    Q4KBlockDot out;
    out.scale = scale;
    out.bias = bias;
    out.dot = dot;
    out.dsum = dsum;
    return out;
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b)
{
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Grid-completion signal: every block counts itself in after its writers
// flush system-wide; the last block clears the counter and raises flag.
__device__ __forceinline__ void signal_grid_done(int32_t *flag, const int32_t *epoch,
                                                 int32_t *counter)
{
    if (threadIdx.x == 0)
    {
        const int done = atomicAdd(counter, 1) + 1;
        if (done == static_cast<int>(gridDim.x))
        {
            *counter = 0;
            __threadfence_system();
            *reinterpret_cast<volatile int32_t *>(flag) =
                *reinterpret_cast<const volatile int32_t *>(epoch);
        }
    }
}

} // namespace lajilao::models::minicpm_o::kernels
