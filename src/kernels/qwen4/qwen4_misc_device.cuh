// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        __device__ __forceinline__ uint32_t sample_mix32(uint32_t x)
        {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return x;
        }

        __device__ __forceinline__ float sample_uniform01(uint32_t x)
        {
            return (static_cast<float>(x) + 0.5f) * 2.3283064365386963e-10f;
        }

        __device__ __forceinline__ uint32_t sample_float_order_key(float f)
        {
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
} // namespace lajilao::models::qwen4::kernels
