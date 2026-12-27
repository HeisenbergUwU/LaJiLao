// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        __device__ __forceinline__ float dot_q8p_k2048(const int8_t *__restrict__ wq,
                                                       const uint16_t *__restrict__ wd,
                                                       const int8_t *__restrict__ xq,
                                                       const uint16_t *__restrict__ xd,
                                                       int lane)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            float acc = 0.0f;
            for (int c = lane; c < 64; c += 32)
            {
                const int off = c * 32;
                const uint4 w0 = *reinterpret_cast<const uint4 *>(wq + off);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(wq + off + 16);
                const uint4 a0 = *reinterpret_cast<const uint4 *>(xq + off);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(xq + off + 16);
                int dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), 0);
                dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
                dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
                dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
                dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
                dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
                dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
                dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
                acc = fmaf(static_cast<float>(dot), half_bits_to_float(wd[c]) *
                                                       half_bits_to_float(xd[c]),
                           acc);
            }
            return warp_sum(acc);
#else
            (void)wq; (void)wd; (void)xq; (void)xd; (void)lane;
            return 0.0f;
#endif
        }

        __device__ __forceinline__ float dot_q8p_k512(const int8_t *__restrict__ wq,
                                                      const uint16_t *__restrict__ wd,
                                                      const int8_t *__restrict__ xq,
                                                      const uint16_t *__restrict__ xd,
                                                      int lane)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int c = lane; // 32 chunks of 16 bytes, 2 chunks per 32-value block
            const int off = c * 16;
            const uint4 wv = *reinterpret_cast<const uint4 *>(wq + off);
            const uint4 av = *reinterpret_cast<const uint4 *>(xq + off);
            int dot = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), 0);
            dot = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), dot);
            dot = __dp4a(static_cast<int>(wv.z), static_cast<int>(av.z), dot);
            dot = __dp4a(static_cast<int>(wv.w), static_cast<int>(av.w), dot);
            const int b = c >> 1;
            const float acc = static_cast<float>(dot) * half_bits_to_float(wd[b]) *
                              half_bits_to_float(xd[b]);
            return warp_sum(acc);
#else
            (void)wq; (void)wd; (void)xq; (void)xd; (void)lane;
            return 0.0f;
#endif
        }
} // namespace lajilao::models::qwen4::kernels
