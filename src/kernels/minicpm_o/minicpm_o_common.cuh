#pragma once

// Small shared helpers for MiniCPM-o sm_75 kernels.
#include "lajilao/core/device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
#include <string>

namespace lajilao::models::minicpm_o::kernels
{

    inline void check_launch(cudaError_t err, const char *op, int device)
    {
        if (err == cudaSuccess)
            return;
        std::ostringstream msg;
        msg << "MiniCPM-o CUDA error in " << op << " (device=" << device << "): "
            << cudaGetErrorString(err);
        throw std::runtime_error(msg.str());
    }

    inline void set_device(int device) { Device(device).set_current(); }

    __device__ __forceinline__ float warp_sum_all(float v)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        return v;
    }

    __device__ __forceinline__ float silu_f(float v) { return v / (1.0f + expf(-v)); }

    struct alignas(4) Q81Raw
    {
        uint16_t d;
        uint16_t s;
        int8_t qs[32];
    };

    __device__ __forceinline__ uint16_t f32_to_f16_bits(float x)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
        return __half_as_ushort(__float2half(x));
#else
        return 0;
#endif
    }

    __device__ __forceinline__ void write_q81_from_warp(float v, int lane, Q81Raw *dst)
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

} // namespace lajilao::models::minicpm_o::kernels
