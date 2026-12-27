// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        __device__ __forceinline__ float rope_inv_freq(int i)
        {
            // theta^(-2*i/64), pair i=0..31
            return powf(1.0e7f, -2.0f * static_cast<float>(i) / 64.0f);
        }

        // Cache layout stores each lane's 8 strided dims (j*32+lane) contiguously:
        // cache[cell][lane*8 + j]. This lets attention read one uint4 per cell per lane.
        __device__ __forceinline__ float half_word(const uint4 &v, int j)
        {
            const uint32_t w = (j < 2) ? v.x : ((j < 4) ? v.y : ((j < 6) ? v.z : v.w));
            const uint32_t bits = (j & 1) ? (w >> 16) : (w & 0xffffu);
            return half_bits_to_float(static_cast<uint16_t>(bits));
        }


        __device__ __forceinline__ float indexer_inv_freq(int pair)
        {
            return powf(1.0e7f, -2.0f * static_cast<float>(pair) / 64.0f);
        }

        __device__ __forceinline__ uint32_t float_order_key(float f)
        {
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }
} // namespace lajilao::models::qwen4::kernels
