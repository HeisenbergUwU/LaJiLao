#pragma once

// Host-side GGUF block dequantization for Cascade-3 token embeddings.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace lajilao::models::cascade3::host_dequant

{
    inline float half_to_float(uint16_t h)
    {
        const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
        uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
        uint32_t out = 0;
        if (exp == 0)
        {
            if (mant == 0)
            {
                out = sign;
            }
            else
            {
                exp = 127 - 15 + 1;
                while ((mant & 0x400u) == 0)
                {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x3FFu;
                out = sign | (exp << 23) | (mant << 13);
            }
        }
        else if (exp == 31)
        {
            out = sign | 0x7F800000u | (mant << 13);
        }
        else
        {
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &out, 4);
        return f;
    }

    inline uint16_t float_to_half(float x)
    {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t abs = u & 0x7FFFFFFFu;
        if (abs >= 0x7F800000u)
            return static_cast<uint16_t>(sign | (abs > 0x7F800000u ? 0x7E00u : 0x7C00u));
        const int e = static_cast<int>((abs >> 23) & 0xFFu) - 127;
        const uint32_t m = abs & 0x7FFFFFu;
        if (e > 15)
            return static_cast<uint16_t>(sign | 0x7C00u);
        if (e >= -14)
        {
            uint32_t he = static_cast<uint32_t>(e + 15);
            uint32_t hm = m >> 13;
            const uint32_t rem = m & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u)))
            {
                if (++hm == 0x400u)
                {
                    hm = 0;
                    ++he;
                }
            }
            if (he >= 31)
                return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (he << 10) | hm);
        }
        if (e < -24)
            return static_cast<uint16_t>(sign);
        const uint32_t mm = m | 0x800000u;
        const int shift = (-14 - e) + 13;
        uint32_t hm = mm >> shift;
        const uint32_t rem = mm & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u)))
            ++hm;
        return static_cast<uint16_t>(sign | hm);
    }

    inline float bf16_to_float(uint16_t b)
    {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    inline const int8_t *iq4_nl_table()
    {
        static const int8_t table[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,  38,  53,  69,  89,  113};
        return table;
    }

    // Dequantize n (multiple of 32) IQ4_NL values from a row pointer.
    inline void iq4_nl_row(const uint8_t *src, int n, float *dst)
    {
        const int blocks = n / 32;
        const int8_t *table = iq4_nl_table();
        for (int b = 0; b < blocks; ++b)
        {
            const uint8_t *blk = src + static_cast<size_t>(b) * 18u;
            uint16_t dbits = 0;
            std::memcpy(&dbits, blk, 2);
            const float d = half_to_float(dbits);
            const uint8_t *qs = blk + 2;
            for (int j = 0; j < 16; ++j)
            {
                dst[b * 32 + j] = d * static_cast<float>(table[qs[j] & 0x0Fu]);
                dst[b * 32 + 16 + j] = d * static_cast<float>(table[qs[j] >> 4]);
            }
        }
    }

    // Dequantize n (multiple of 32) Q8_0 values from a row pointer.
    inline void q8_0_row(const uint8_t *src, int n, float *dst)
    {
        const int blocks = n / 32;
        for (int b = 0; b < blocks; ++b)
        {
            const uint8_t *blk = src + static_cast<size_t>(b) * 34u;
            uint16_t dbits = 0;
            std::memcpy(&dbits, blk, 2);
            const float d = half_to_float(dbits);
            for (int j = 0; j < 32; ++j)
                dst[b * 32 + j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
        }
    }

    // Dequantize n (multiple of 32) Q5_0 values from a row pointer.
    inline void q5_0_row(const uint8_t *src, int n, float *dst)
    {
        const int blocks = n / 32;
        for (int b = 0; b < blocks; ++b)
        {
            const uint8_t *blk = src + static_cast<size_t>(b) * 22u;
            uint16_t dbits = 0;
            uint32_t qh = 0;
            std::memcpy(&dbits, blk, 2);
            std::memcpy(&qh, blk + 2, 4);
            const float d = half_to_float(dbits);
            const uint8_t *qs = blk + 6;
            for (int j = 0; j < 16; ++j)
            {
                const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10u);
                const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                const int32_t x0 = ((qs[j] & 0x0Fu) | xh0) - 16;
                const int32_t x1 = ((qs[j] >> 4) | xh1) - 16;
                dst[b * 32 + j] = static_cast<float>(x0) * d;
                dst[b * 32 + 16 + j] = static_cast<float>(x1) * d;
            }
        }
    }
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
            q5_0_row(src, n, dst);
        else if (quant == 8)
            q8_0_row(src, n, dst);
        else if (quant == 12)
            q4_k_row(src, dst, n);
        else
            throw std::runtime_error("Cascade-3: unsupported token_embd quant type " +
                                     std::to_string(quant));
    }
} // namespace lajilao::models::cascade3::host_dequant
