// Shared Turing sm_75 helpers for Cascade-3 kernels. No cp.async/TMA/BF16 math.
#pragma once

#include "lajilao/core/device.hpp"
#include "lajilao/kernels/cascade3/cascade3_types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
#include <string>

namespace lajilao::models::cascade3::kernels
{
    using Q81 = ::lajilao::models::cascade3::Q81Block;

    inline void check_launch(cudaError_t err, const char *op, int device)
    {
        if (err == cudaSuccess)
            return;
        std::ostringstream msg;
        msg << "Cascade-3 CUDA error in " << op << " (device=" << device << "): "
            << cudaGetErrorString(err);
        throw std::runtime_error(msg.str());
    }

    inline void set_device(int device)
    {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur == device)
            return;
        Device(device).set_current();
    }

    __device__ __forceinline__ float warp_sum_all(float v)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        return v;
    }

    __device__ __forceinline__ float sigmoid_f(float v)
    {
        return 1.0f / (1.0f + expf(-v));
    }

    __device__ __forceinline__ float silu_f(float v)
    {
        return v / (1.0f + expf(-v));
    }

    __device__ __forceinline__ uint16_t f32_to_f16_bits(float x)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
        return __half_as_ushort(__float2half(x));
#else
        return 0;
#endif
    }

    __device__ __forceinline__ float f16_bits_to_f32(uint16_t bits)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
        return __half2float(__ushort_as_half(bits));
#else
        return 0.0f;
#endif
    }

    __device__ __forceinline__ int dp4a_pair(const uint4 &w0, const uint4 &w1,
                                             const uint4 &a0, const uint4 &a1, int acc = 0)
    {
        acc = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), acc);
        acc = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), acc);
        acc = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), acc);
        acc = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), acc);
        acc = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), acc);
        acc = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), acc);
        acc = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), acc);
        return __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), acc);
    }

    __device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t *p)
    {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    __device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t *p)
    {
        return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                     (static_cast<uint16_t>(p[1]) << 8));
    }

    __device__ __forceinline__ void write_q8_block_from_warp(float v, int lane, Q81 *dst)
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
        float sum = static_cast<float>(q);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (lane == 0)
        {
            dst->d = f32_to_f16_bits(d);
            const float s = d * sum;
            dst->s = f32_to_f16_bits(fminf(fmaxf(s, -65504.0f), 65504.0f));
        }
    }

    // Block size 32: Q5_0 = 22 bytes (d, qh[4], qs[16]), Q8_0 = 34 bytes (d, qs[32]).
    constexpr int kQ5BlockBytes = 22;
    constexpr int kQ8BlockBytes = 34;

    // Spread 4 low bits into the 4th bit of each byte of a uint32.
    __device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits)
    {
        return ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) |
               ((bits & 8u) << 25);
    }

    // Q5_0 block dot: weights are 5-bit values minus 16, activations Q8_1.
    __device__ __forceinline__ float dot_q5_0_block_f32(const uint8_t *blk, const Q81 *act)
    {
        const float dw = f16_bits_to_f32(load_u16_unaligned(blk));
        const float dx = f16_bits_to_f32(act->d);
        const uint32_t qh = load_u32_unaligned(blk + 2);
        const uint8_t *qs = blk + 6;
        int dot = 0;
        int dsum = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            const uint32_t sw = load_u32_unaligned(qs + g * 4);
            const uint32_t lo = sw & 0x0F0F0F0Fu;
            const uint32_t hi = (sw >> 4) & 0x0F0F0F0Fu;
            const uint32_t w0 = lo | spread_high_bits((qh >> (4 * g)) & 0xFu);
            const uint32_t w1 = hi | spread_high_bits((qh >> (16 + 4 * g)) & 0xFu);
            const uint32_t a0 =
                *reinterpret_cast<const uint32_t *>(act->qs + 4 * g);
            const uint32_t a1 =
                *reinterpret_cast<const uint32_t *>(act->qs + 16 + 4 * g);
            dot = __dp4a(static_cast<int>(w0), static_cast<int>(a0), dot);
            dot = __dp4a(static_cast<int>(w1), static_cast<int>(a1), dot);
            dsum = __dp4a(0x01010101, static_cast<int>(a0), dsum);
            dsum = __dp4a(0x01010101, static_cast<int>(a1), dsum);
        }
        return dw * dx * static_cast<float>(dot - 16 * dsum);
    }

    __device__ __forceinline__ float dot_q8_0_block_f32(const uint8_t *blk, const Q81 *act)
    {
        const float dw = f16_bits_to_f32(load_u16_unaligned(blk));
        const float dx = f16_bits_to_f32(act->d);
        const uint8_t *qs = blk + 2;
        int dot = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g)
        {
            const uint32_t w = load_u32_unaligned(qs + g * 4);
            const uint32_t a =
                *reinterpret_cast<const uint32_t *>(act->qs + 4 * g);
            dot = __dp4a(static_cast<int>(w), static_cast<int>(a), dot);
        }
        return dw * dx * static_cast<float>(dot);
    }

    __device__ __forceinline__ void signal_grid_done_c3(int32_t *flag,
                                                         const int32_t *epoch_dev,
                                                         int32_t epoch_scalar,
                                                         int32_t *counter)
    {
        if (threadIdx.x == 0)
        {
            const int done = atomicAdd(counter, 1) + 1;
            if (done == static_cast<int>(gridDim.x))
            {
                *counter = 0;
                __threadfence_system();
                const int32_t e =
                    epoch_dev ? *reinterpret_cast<const volatile int32_t *>(epoch_dev)
                              : epoch_scalar;
                *reinterpret_cast<volatile int32_t *>(flag) = e;
            }
        }
    }

} // namespace lajilao::models::cascade3::kernels
