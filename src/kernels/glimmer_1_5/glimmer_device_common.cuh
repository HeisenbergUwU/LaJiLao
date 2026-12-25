#pragma once

// Shared sm_75-safe __device__ helpers used by the Glimmer kernels.
// Pure header-only device utilities (no host code): warp/subgroup reductions,
// Q8_1 quantization store, aligned float4 loads, fp16-bit conversion and the
// Q4_K scale/min decoder. Keeping them here removes copies scattered across
// glimmer_ops.cu / glimmer_dflash.cu while remaining bit-identical.

#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace glimmer_dev
{

    // Full-warp sum with XOR butterfly (same reduction tree as fused_ops/batch).
    __device__ __forceinline__ float warp_reduce_sum(float v)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        return v;
    }

    // Full-warp sum with shrinking shuffle-down (q6k / topk style).
    __device__ __forceinline__ float warp_reduce_sum_down(float v)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        return v;
    }

    __device__ __forceinline__ float subgroup_max8(float v)
    {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        return v;
    }

    __device__ __forceinline__ int subgroup_sum8(int v)
    {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    }

    // Block-wide sum over active warps; `warp_sums` must hold >= ceil(blockDim/32) floats.
    __device__ __forceinline__ float block_reduce_sum(float v, float *warp_sums, int tid)
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        v = warp_reduce_sum(v);
        if (lane == 0)
            warp_sums[warp] = v;
        __syncthreads();
        if (warp == 0)
        {
            const int nwarps = static_cast<int>(blockDim.x) >> 5;
            float tot = (lane < nwarps) ? warp_sums[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0)
                warp_sums[0] = tot;
        }
        __syncthreads();
        const float tot = warp_sums[0];
        __syncthreads();
        return tot;
    }

    __device__ __forceinline__ float block_reduce_max(float v, float *warp_vals, int tid)
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0)
            warp_vals[warp] = v;
        __syncthreads();
        if (warp == 0)
        {
            const int nwarps = static_cast<int>(blockDim.x) >> 5;
            float tot = (lane < nwarps) ? warp_vals[lane] : -INFINITY;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
            if (lane == 0)
                warp_vals[0] = tot;
        }
        __syncthreads();
        const float tot = warp_vals[0];
        __syncthreads();
        return tot;
    }

    __device__ __forceinline__ float4 load4(const float *p)
    {
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)
            return *reinterpret_cast<const float4 *>(p);
        return make_float4(p[0], p[1], p[2], p[3]);
    }

    __device__ __forceinline__ float half_bits_to_float(uint16_t bits)
    {
        __half h;
        memcpy(&h, &bits, sizeof(h));
        return __half2float(h);
    }

    // Quantize one 32-element Q8_1 block via an 8-lane subgroup (4 values/lane).
    // `out` points at a 36-byte block: [half d, half s, int8 qs[32]].
    __device__ __forceinline__ void quant_store_q8_1(float v0, float v1, float v2, float v3,
                                                     void *out, int lane, bool valid)
    {
        const int sub = lane & 7;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = subgroup_max8(amax);
        float d = 0.0f;
        int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (amax > 0.0f)
        {
            d = amax / 127.0f;
            if (d > 0.0f)
            {
                const float inv = 1.0f / d;
                q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
                q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
                q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
                q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
            }
            else
            {
                d = 0.0f;
            }
        }
        const int qsum = subgroup_sum8(q0 + q1 + q2 + q3);
        if (valid)
        {
            uint8_t *p = static_cast<uint8_t *>(out);
            const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu) |
                                    ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                    ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                    ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            *reinterpret_cast<int32_t *>(p + 4 + (sub << 2)) = static_cast<int32_t>(packed);
            if (sub == 0)
            {
                *reinterpret_cast<__half *>(p) = __float2half_rn(d);
                *reinterpret_cast<__half *>(p + 2) =
                    __float2half_rn(d * static_cast<float>(qsum));
            }
        }
    }

    // Q4_K 6-bit scale/min unpack (idx in 0..7, header scales start at sc12).
    __device__ __forceinline__ void decode_k4_scale_min(int idx, const uint8_t *sc12, int &sc,
                                                        int &mn)
    {
        if (idx < 4)
        {
            sc = static_cast<int>(sc12[idx] & 63u);
            mn = static_cast<int>(sc12[idx + 4] & 63u);
        }
        else
        {
            sc = static_cast<int>((sc12[idx + 4] & 0x0Fu) | ((sc12[idx - 4] >> 6) << 4));
            mn = static_cast<int>((sc12[idx + 4] >> 4) | ((sc12[idx] >> 6) << 4));
        }
    }

} // namespace glimmer_dev
