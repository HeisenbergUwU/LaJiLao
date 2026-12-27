// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        __device__ __forceinline__ void q4_block_dot8(
            const uint4 *w, const uint4 *ap, float d8, int sb, int base8, float &out)
        {
            (void)base8;
            const uint8_t *blk = reinterpret_cast<const uint8_t *>(w);
            const int8_t *act = reinterpret_cast<const int8_t *>(ap);
            const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb, act, d8);
            out = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                       qd.bias * d8 * static_cast<float>(qd.dsum));
        }
} // namespace lajilao::models::qwen4::kernels
