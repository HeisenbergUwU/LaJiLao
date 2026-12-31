#pragma once

// Host-side GGUF block dequantization for Cascade-3 token embeddings.
#include "lajilao/models/qwen4/qwen4_host_dequant.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace lajilao::models::cascade3::host_dequant
{
    inline float half_to_float(uint16_t h) { return qwen4::host_dequant::half_to_float(h); }

    // Q4_K block (256 values, 144 bytes) row dequant.
    inline void q4_k_row(const uint8_t *src, float *dst, int n)
    {
        const int blocks = n / 256;
        for (int b = 0; b < blocks; ++b)
        {
            const uint8_t *blk = src + static_cast<size_t>(b) * 144u;
            uint16_t dbits = 0, minbits = 0;
            std::memcpy(&dbits, blk, 2);
            std::memcpy(&minbits, blk + 2, 2);
            const float d = half_to_float(dbits);
            const float dmin = half_to_float(minbits);
            const uint8_t *scales = blk + 4;
            const uint8_t *qs = blk + 16;
            float *out = dst + static_cast<size_t>(b) * 256u;

            auto scale_min = [&](int j, uint8_t &sc, uint8_t &mn)
            {
                if (j < 4)
                {
                    sc = scales[j] & 63u;
                    mn = scales[j + 4] & 63u;
                }
                else
                {
                    sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) |
                                              ((scales[j - 4] >> 6) << 4));
                    mn = static_cast<uint8_t>((scales[j + 4] >> 4) |
                                              ((scales[j] >> 6) << 4));
                }
            };

            int is = 0;
            for (int j = 0; j < 256; j += 64)
            {
                uint8_t sc = 0, mn = 0;
                scale_min(is + 0, sc, mn);
                const float d1 = d * sc;
                const float m1 = dmin * mn;
                scale_min(is + 1, sc, mn);
                const float d2 = d * sc;
                const float m2 = dmin * mn;
                const uint8_t *q = qs + (j / 64) * 32;
                for (int l = 0; l < 32; ++l)
                {
                    out[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
                    out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
                }
                is += 2;
            }
        }
    }

    inline void dequant_row(int quant, const uint8_t *src, float *dst, int n)
    {
        if (quant == 6)
            qwen4::host_dequant::q5_0_row(src, n, dst);
        else if (quant == 8)
            qwen4::host_dequant::q8_0_row(src, n, dst);
        else if (quant == 12)
            q4_k_row(src, dst, n);
        else
            throw std::runtime_error("Cascade-3: unsupported token_embd quant type " +
                                     std::to_string(quant));
    }
} // namespace lajilao::models::cascade3::host_dequant
