// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        template <int QT>
        __device__ __forceinline__ void load_qk_lane(const uint4 *w, int sb, int first,
                                                     uint4 &header, uint4 &qh0, uint4 &qh1,
                                                     uint4 &packed)
        {
            if (QT == 12)
            {
                header = __ldg(w);
                packed = __ldg(w + 1 + sb);
                qh0 = qh1 = make_uint4(0, 0, 0, 0);
            }
            else
            {
                header = __ldg(w);
                qh0 = __ldg(w + 1);
                qh1 = __ldg(w + 2);
                packed = __ldg(w + 3 + sb);
            }
        }

        template <int QT>
        __device__ __forceinline__ int qk_uint4_stride()
        {
            return QT == 12 ? 9 : 11;
        }

        template <int QT>
        __device__ __forceinline__ float qk_block_dot(const uint4 *w, int sb, int first,
                                                      const int *act)
        {
            (void)first;
            const int shift = 8 * (sb & 3);
            const int nib = (sb & 1) ? 4 : 0;
            if constexpr (QT == 12)
            {
                const uint4 header = __ldg(w);
                const unsigned dm = header.x;
                const unsigned a = header.y >> shift;
                const unsigned b = header.z >> shift;
                const unsigned c = header.w >> shift;
                const unsigned sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
                const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
                const int g = sb >> 1;
                const uint4 qa = __ldg(w + 1 + 2 * g);
                const uint4 qb = __ldg(w + 2 + 2 * g);
                const unsigned words[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
                const unsigned mask = nib ? 0x0f0f0f0fu : 0x0f0f0f0fu;
                const int rshift = nib ? 4 : 0;
                const unsigned ds = static_cast<unsigned>(act[0]);
                const float d8 = half_bits_to_float(static_cast<uint16_t>(ds & 0xffffu));
                int dot = 0, dot_sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int qv = static_cast<int>(((nib ? (words[i] >> rshift) : words[i]) & mask));
                    const int av = act[i + 1];
                    dot = __dp4a(qv, av, dot);
                    dot_sum = __dp4a(0x01010101, av, dot_sum);
                }
                (void)mask;
                const float s8 = d8 * static_cast<float>(dot_sum);
                return fmaf(d_w * static_cast<float>(sc) * d8, static_cast<float>(dot),
                            -dmin * static_cast<float>(mn) * s8);
            }
            else
            {
                const uint4 header = __ldg(w);
                const uint4 qh0 = __ldg(w + 1);
                const uint4 qh1 = __ldg(w + 2);
                const unsigned dm = header.x;
                const unsigned a = header.y >> shift;
                const unsigned b = header.z >> shift;
                const unsigned c = header.w >> shift;
                const unsigned sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
                const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
                const int g = sb >> 1;
                const uint4 qa = __ldg(w + 3 + 2 * g);
                const uint4 qb = __ldg(w + 4 + 2 * g);
                const unsigned words[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
                const unsigned qhw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
                const unsigned ds = static_cast<unsigned>(act[0]);
                const float d8 = half_bits_to_float(static_cast<uint16_t>(ds & 0xffffu));
                int dot = 0, dot_sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    unsigned qv = nib ? ((words[i] >> 4) & 0x0f0f0f0fu)
                                      : (words[i] & 0x0f0f0f0fu);
                    qv |= ((qhw[i] >> sb) & 0x01010101u) << 4;
                    const int av = act[i + 1];
                    dot = __dp4a(static_cast<int>(qv), av, dot);
                    dot_sum = __dp4a(0x01010101, av, dot_sum);
                }
                const float s8 = d8 * static_cast<float>(dot_sum);
                return fmaf(d_w * static_cast<float>(sc) * d8, static_cast<float>(dot),
                            -dmin * static_cast<float>(mn) * s8);
            }
        }

        template <int QT>
        __device__ __forceinline__ void qk_block_dot_pair(const uint4 *wg, const uint4 *wu, int sb,
                                                          const int *act, float &out_g,
                                                          float &out_u)
        {
            const int shift = 8 * (sb & 3);
            const int nib = (sb & 1) ? 4 : 0;
            const unsigned ds = static_cast<unsigned>(act[0]);
            const float d8 = half_bits_to_float(static_cast<uint16_t>(ds & 0xffffu));
            const int av[8] = {act[1], act[2], act[3], act[4],
                               act[5], act[6], act[7], act[8]};
            int dsum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dsum = __dp4a(0x01010101, av[i], dsum);
            const float s8 = d8 * static_cast<float>(dsum);
            if constexpr (QT == 12)
            {
                const uint4 hg = __ldg(wg);
                const uint4 hu = __ldg(wu);
                const int g = sb >> 1;
                const uint4 qga = __ldg(wg + 1 + 2 * g);
                const uint4 qgb = __ldg(wg + 2 + 2 * g);
                const uint4 qua = __ldg(wu + 1 + 2 * g);
                const uint4 qub = __ldg(wu + 2 + 2 * g);
                const unsigned gw[8] = {qga.x, qga.y, qga.z, qga.w, qgb.x, qgb.y, qgb.z, qgb.w};
                const unsigned uw[8] = {qua.x, qua.y, qua.z, qua.w, qub.x, qub.y, qub.z, qub.w};
                int dg = 0, du = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const unsigned qg = nib ? ((gw[i] >> 4) & 0x0f0f0f0fu)
                                            : (gw[i] & 0x0f0f0f0fu);
                    const unsigned qu = nib ? ((uw[i] >> 4) & 0x0f0f0f0fu)
                                            : (uw[i] & 0x0f0f0f0fu);
                    dg = __dp4a(static_cast<int>(qg), av[i], dg);
                    du = __dp4a(static_cast<int>(qu), av[i], du);
                }
                auto scales = [&](const uint4 &h, unsigned &sc, unsigned &mn)
                {
                    const unsigned a = h.y >> shift;
                    const unsigned b = h.z >> shift;
                    const unsigned c = h.w >> shift;
                    sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                    mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                };
                unsigned gsc, gmn, usc, umn;
                scales(hg, gsc, gmn);
                scales(hu, usc, umn);
                const float gdw = half_bits_to_float(static_cast<uint16_t>(hg.x & 0xffffu));
                const float gdmin = half_bits_to_float(static_cast<uint16_t>(hg.x >> 16));
                const float udw = half_bits_to_float(static_cast<uint16_t>(hu.x & 0xffffu));
                const float udmin = half_bits_to_float(static_cast<uint16_t>(hu.x >> 16));
                out_g = fmaf(gdw * static_cast<float>(gsc) * d8, static_cast<float>(dg),
                             -gdmin * static_cast<float>(gmn) * s8);
                out_u = fmaf(udw * static_cast<float>(usc) * d8, static_cast<float>(du),
                             -udmin * static_cast<float>(umn) * s8);
            }
            else
            {
                const uint4 hg = __ldg(wg);
                const uint4 hu = __ldg(wu);
                const uint4 qgh0 = __ldg(wg + 1);
                const uint4 qgh1 = __ldg(wg + 2);
                const uint4 quh0 = __ldg(wu + 1);
                const uint4 quh1 = __ldg(wu + 2);
                const int g = sb >> 1;
                const uint4 qga = __ldg(wg + 3 + 2 * g);
                const uint4 qgb = __ldg(wg + 4 + 2 * g);
                const uint4 qua = __ldg(wu + 3 + 2 * g);
                const uint4 qub = __ldg(wu + 4 + 2 * g);
                const unsigned gw[8] = {qga.x, qga.y, qga.z, qga.w, qgb.x, qgb.y, qgb.z, qgb.w};
                const unsigned uw[8] = {qua.x, qua.y, qua.z, qua.w, qub.x, qub.y, qub.z, qub.w};
                const unsigned gqh[8] = {qgh0.x, qgh0.y, qgh0.z, qgh0.w,
                                         qgh1.x, qgh1.y, qgh1.z, qgh1.w};
                const unsigned uqh[8] = {quh0.x, quh0.y, quh0.z, quh0.w,
                                         quh1.x, quh1.y, quh1.z, quh1.w};
                int dg = 0, du = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    unsigned qg = nib ? ((gw[i] >> 4) & 0x0f0f0f0fu)
                                      : (gw[i] & 0x0f0f0f0fu);
                    unsigned qu = nib ? ((uw[i] >> 4) & 0x0f0f0f0fu)
                                      : (uw[i] & 0x0f0f0f0fu);
                    qg |= ((gqh[i] >> sb) & 0x01010101u) << 4;
                    qu |= ((uqh[i] >> sb) & 0x01010101u) << 4;
                    dg = __dp4a(static_cast<int>(qg), av[i], dg);
                    du = __dp4a(static_cast<int>(qu), av[i], du);
                }
                auto scales = [&](const uint4 &h, unsigned &sc, unsigned &mn)
                {
                    const unsigned a = h.y >> shift;
                    const unsigned b = h.z >> shift;
                    const unsigned c = h.w >> shift;
                    sc = (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                    mn = (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                };
                unsigned gsc, gmn, usc, umn;
                scales(hg, gsc, gmn);
                scales(hu, usc, umn);
                const float gdw = half_bits_to_float(static_cast<uint16_t>(hg.x & 0xffffu));
                const float gdmin = half_bits_to_float(static_cast<uint16_t>(hg.x >> 16));
                const float udw = half_bits_to_float(static_cast<uint16_t>(hu.x & 0xffffu));
                const float udmin = half_bits_to_float(static_cast<uint16_t>(hu.x >> 16));
                out_g = fmaf(gdw * static_cast<float>(gsc) * d8, static_cast<float>(dg),
                             -gdmin * static_cast<float>(gmn) * s8);
                out_u = fmaf(udw * static_cast<float>(usc) * d8, static_cast<float>(du),
                             -udmin * static_cast<float>(umn) * s8);
            }
        }

        // Q6_K single block dot: 8 lanes per row, segment seg=lane&7 (like q6k::gemv).
        __device__ __forceinline__ float q6k_block_dot(const uint8_t *blk, int seg,
                                                       const Q81Block *q8)
        {
            const float d = half_bits_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
            const int h = seg >> 2;
            const int t = seg & 3;
            const int sc0 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t]));
            const int sc1 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t + 1]));
            const int ql_seg_off = h * 64 + ((t & 1) ? 32 : 0);
            const int qh_seg_off = 128 + h * 32;
            const int nib_shift = (t >= 2) ? 4 : 0;
            const int hi_shift = 2 * t;
            int packed[8];
#pragma unroll
            for (int wi = 0; wi < 8; ++wi)
            {
                const uint32_t qlw = load_u32_unaligned2(blk + ql_seg_off + wi * 4);
                const uint32_t qhw = load_u32_unaligned2(blk + qh_seg_off + wi * 4);
                packed[wi] = static_cast<int>(((qlw >> nib_shift) & 0x0F0F0F0Fu) |
                                              (((qhw >> hi_shift) & 0x03030303u) << 4));
            }
            const float d8 = half_bits_to_float(q8->d);
            const uint8_t *qs8 = reinterpret_cast<const uint8_t *>(q8->qs);
            int sumi0 = 0, sumi1 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi0 = __dp4a(packed[wi], u, sumi0);
                sumi0 = __dp4a(static_cast<int>(0xE0E0E0E0u), u, sumi0);
            }
#pragma unroll
            for (int wi = 4; wi < 8; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi1 = __dp4a(packed[wi], u, sumi1);
                sumi1 = __dp4a(static_cast<int>(0xE0E0E0E0u), u, sumi1);
            }
            const float combined =
                static_cast<float>(sc0) * static_cast<float>(sumi0) +
                static_cast<float>(sc1) * static_cast<float>(sumi1);
            return d * d8 * combined;
        }


        __device__ __forceinline__ void decode_k4_scale_min(const uint8_t *scales, int sb,
                                                            float &sc, float &mn)
        {
            uint32_t s, m;
            if (sb < 4)
            {
                s = scales[sb] & 63u;
                m = scales[sb + 4] & 63u;
            }
            else
            {
                s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
                m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
            }
            sc = static_cast<float>(s);
            mn = static_cast<float>(m);
        }
} // namespace lajilao::models::qwen4::kernels
