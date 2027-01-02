// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_moe_device.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        __global__ void moe_csr_kernel(const int32_t *__restrict__ ids,
                                       int32_t *__restrict__ offsets,
                                       int32_t *__restrict__ expert_src, int T,
                                       int32_t *__restrict__ tile_offsets)
        {
            const int tid = static_cast<int>(threadIdx.x);
            __shared__ int counts[256];
            __shared__ int cursor[256];
            if (tid < 256)
                counts[tid] = 0;
            __syncthreads();
            const int total = T * 8;
            for (int s = tid; s < total; s += 256)
                atomicAdd(&counts[ids[s]], 1);
            __syncthreads();
            if (tid == 0)
            {
                int off = 0;
                int toff = 0;
                for (int e = 0; e < 256; ++e)
                {
                    offsets[e] = off;
                    if (tile_offsets != nullptr)
                        tile_offsets[e] = toff;
                    off += counts[e];
                    if (tile_offsets != nullptr)
                        toff += (counts[e] + 63) / 64;
                }
                offsets[256] = off;
                if (tile_offsets != nullptr)
                    tile_offsets[256] = toff;
            }
            __syncthreads();
            if (tid < 256)
                cursor[tid] = offsets[tid];
            __syncthreads();
            for (int s = tid; s < total; s += 256)
            {
                const int e = ids[s];
                const int dest = atomicAdd(&cursor[e], 1);
                expert_src[dest] = s;
            }
        }

        __global__ void moe_slot_reduce_kernel(const float *__restrict__ pair_out,
                                               const float *__restrict__ weights,
                                               const float *__restrict__ shared_out,
                                               const float *__restrict__ sg_out,
                                               float *__restrict__ y, int N, int T,
                                               int include_shared)
        {
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
            if (idx >= N)
                return;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s)
            {
                const int slot = t * 8 + s;
                sum = fmaf(weights[slot],
                           pair_out[static_cast<size_t>(slot) * N + idx], sum);
            }
            if (include_shared)
                sum += sg_out[t] * shared_out[static_cast<size_t>(t) * N + idx];
            y[static_cast<size_t>(t) * N + idx] = sum;
        }

        __global__ void moe_slot_reduce_vec4_kernel(const float *__restrict__ pair_out,
                                                    const float *__restrict__ weights,
                                                    const float *__restrict__ shared_out,
                                                    const float *__restrict__ sg_out,
                                                    float *__restrict__ y, int N, int T,
                                                    int include_shared)
        {
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int idx4 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                              static_cast<int>(threadIdx.x)) *
                             4;
            if (idx4 >= N)
                return;
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < 8; ++s)
            {
                const int slot = t * 8 + s;
                const float w = weights[slot];
                const float4 v = *reinterpret_cast<const float4 *>(
                    pair_out + static_cast<size_t>(slot) * N + idx4);
                sum.x = fmaf(w, v.x, sum.x);
                sum.y = fmaf(w, v.y, sum.y);
                sum.z = fmaf(w, v.z, sum.z);
                sum.w = fmaf(w, v.w, sum.w);
            }
            if (include_shared)
            {
                const float w = sg_out[t];
                const float4 v = *reinterpret_cast<const float4 *>(
                    shared_out + static_cast<size_t>(t) * N + idx4);
                sum.x = fmaf(w, v.x, sum.x);
                sum.y = fmaf(w, v.y, sum.y);
                sum.z = fmaf(w, v.z, sum.z);
                sum.w = fmaf(w, v.w, sum.w);
            }
            *reinterpret_cast<float4 *>(y + static_cast<size_t>(t) * N + idx4) = sum;
        }

        template <int QT>
        __global__ void __launch_bounds__(256, 2) moe_gate_up_tc3_kernel(
            const uint8_t *__restrict__ gate_exps, const uint8_t *__restrict__ up_exps,
            const Q81Block *__restrict__ xq, const int32_t *__restrict__ offsets,
            const int32_t *__restrict__ expert_src, Q81Block *__restrict__ acts_q8, int chunks,
            int F, int split_rank, const int32_t *__restrict__ tile_offsets)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int MAXM = 64;
            const int expert_rows = (split_rank >= 0) ? (F / 2) : F;
            const int blocks_per_rank = expert_rows / 32;
            const int rb = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp & 1;
            const int wt = warp >> 1;
            const int g = lane >> 2;
            const int tig = lane & 3;
            constexpr int kBlockBytes = (QT == 12) ? 144 : 176;
            const int block_bytes = kBlockBytes;
            const int seg_per_row = block_bytes >> 4;
            const size_t row_bytes = static_cast<size_t>(chunks) * block_bytes;
            const size_t expert_bytes = row_bytes * static_cast<size_t>(expert_rows);
            constexpr int XQ_STRIDE = 256;
            __shared__ __align__(16) uint8_t s_buf[2 * 32 * kBlockBytes];
            __shared__ __align__(16) int8_t s_xq[64 * XQ_STRIDE];
            __shared__ __align__(16) float s_dx[8 * 64];
            __shared__ __align__(16) float s_sx[8 * 64];
            __shared__ __align__(16) uint16_t s_sc[(QT == 13) ? (64 * 8) : 1];
            __shared__ __align__(16) uint32_t s_sch[(QT == 12) ? (64 * 12) : 1];
            const int row_local0 = wm * 16 + g;
            const int row_local1 = row_local0 + 8;
            const int total_tiles = tile_offsets[kExperts];
            for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles;
                 tile += static_cast<int>(gridDim.y))
            {
                int lo = 0, hi = kExperts;
                while (lo + 1 < hi)
                {
                    const int mid = (lo + hi) >> 1;
                    if (tile_offsets[mid] <= tile)
                        lo = mid;
                    else
                        hi = mid;
                }
                const int e = lo;
                const int start = offsets[e];
                const int end = offsets[e + 1];
                const int rel = tile - tile_offsets[e];
                const int base_slot = start + rel * MAXM;
                const int M = min(MAXM, end - base_slot);
                if (M <= 0)
                    continue;
                const uint8_t *g_exp = gate_exps + static_cast<size_t>(e) * expert_bytes;
                const uint8_t *u_exp = up_exps + static_cast<size_t>(e) * expert_bytes;
                float acc_g[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                float acc_u[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                for (int k = 0; k < chunks; ++k)
                {
                    if constexpr (QT == 13)
                    {
                    const int xq_total = M * 8;
                    const int xq_per_w = (xq_total + 7) / 8;
                    for (int jj = lane; jj < xq_per_w; jj += 32)
                    {
                        const int idx = warp * xq_per_w + jj;
                        if (idx >= xq_total)
                            break;
                        const int t_loc = idx >> 3;
                        const int b = idx & 7;
                        const int bs = (b + t_loc) & 7;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(
                            s_xq + t_loc * XQ_STRIDE + bs * 32);
                        const int sw = ((b >> 2) & 1) << 4;
                        const int src = expert_src[base_slot + t_loc];
                        const int t = src >> 3;
                        const Q81Block *qb =
                            xq + static_cast<size_t>(t) * (2048 / 32) + k * 8 + b;
                        const uint32_t *w = reinterpret_cast<const uint32_t *>(qb->qs);
                        const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                        const uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
                        *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(w0, w4, w1, w5);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(w2, w6, w3, w7);
                        const float dx = half_bits_to_float(qb->d);
                        int qsum = __dp4a(0x01010101, static_cast<int>(w0), 0);
                        qsum = __dp4a(0x01010101, static_cast<int>(w1), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w2), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w3), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w4), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w5), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w6), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w7), qsum);
                        const int tp = t_loc >> 1;
                        const int swb = b ^ (tp & 7);
                        const int didx = tp * 16 + swb * 2 + (t_loc & 1);
                        s_dx[didx] = dx;
                        s_sx[didx] = dx * static_cast<float>(qsum);
                    }
                    }
                    else
                    {
                    for (int idx = tid; idx < M * 8; idx += 256)
                    {
                        const int t_loc = idx >> 3;
                        const int b = idx & 7;
                        const int bs = (b + t_loc) & 7;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(
                            s_xq + t_loc * XQ_STRIDE + bs * 32);
                        const int sw = ((b >> 2) & 1) << 4;
                        const int src = expert_src[base_slot + t_loc];
                        const int t = src >> 3;
                        const Q81Block *qb =
                            xq + static_cast<size_t>(t) * (2048 / 32) + k * 8 + b;
                        const uint32_t *w = reinterpret_cast<const uint32_t *>(qb->qs);
                        const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                        const uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
                        *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(w0, w4, w1, w5);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(w2, w6, w3, w7);
                        const float dx = half_bits_to_float(qb->d);
                        int qsum = __dp4a(0x01010101, static_cast<int>(w0), 0);
                        qsum = __dp4a(0x01010101, static_cast<int>(w1), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w2), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w3), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w4), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w5), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w6), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w7), qsum);
                        const int tp = t_loc >> 1;
                        const int swb = b ^ (tp & 7);
                        const int didx = tp * 16 + swb * 2 + (t_loc & 1);
                        s_dx[didx] = dx;
                        s_sx[didx] = dx * static_cast<float>(qsum);
                    }
                    }
                    for (int idx = tid; idx < 32 * seg_per_row; idx += 256)
                    {
                        const int r = idx / seg_per_row;
                        const int seg = idx - r * seg_per_row;
                        const size_t off = static_cast<size_t>(rb * 32 + r) * row_bytes +
                                           static_cast<size_t>(k) * block_bytes + seg * 16u;
                        *reinterpret_cast<uint4 *>(s_buf + r * kBlockBytes + seg * 16) =
                            *reinterpret_cast<const uint4 *>(g_exp + off);
                        *reinterpret_cast<uint4 *>(s_buf + (32 + r) * kBlockBytes + seg * 16) =
                            *reinterpret_cast<const uint4 *>(u_exp + off);
                    }
                    if constexpr (QT == 13)
                    {
                        if (tid >= 192)
                        {
                            const int r64 = tid - 192;
                            const bool is_up = r64 >= 32;
                            const int rr = is_up ? (r64 - 32) : r64;
                            const uint8_t *base = is_up ? u_exp : g_exp;
                            const uint4 hdr = *reinterpret_cast<const uint4 *>(
                                base + static_cast<size_t>(rb * 32 + rr) * row_bytes +
                                static_cast<size_t>(k) * block_bytes);
                            uint16_t p[8];
                            const uint32_t sy = hdr.y;
                            const uint32_t sz = hdr.z;
                            const uint32_t sw = hdr.w;
#pragma unroll
                            for (int sb = 0; sb < 4; ++sb)
                            {
                                const uint32_t sc = (sy >> (8 * sb)) & 63u;
                                const uint32_t mn = (sz >> (8 * sb)) & 63u;
                                p[sb] = static_cast<uint16_t>(sc | (mn << 8));
                            }
#pragma unroll
                            for (int sb = 0; sb < 4; ++sb)
                            {
                                const uint32_t hb = (sw >> (8 * sb)) & 0xffu;
                                const uint32_t prev = (sy >> (8 * sb)) & 0xffu;
                                const uint32_t cur = (sz >> (8 * sb)) & 0xffu;
                                const uint32_t sc = (hb & 15u) | ((prev >> 6) << 4);
                                const uint32_t mn = (hb >> 4) | ((cur >> 6) << 4);
                                p[4 + sb] = static_cast<uint16_t>(sc | (mn << 8));
                            }
                            *reinterpret_cast<uint4 *>(s_sc + r64 * 8) =
                                *reinterpret_cast<const uint4 *>(p);
                        }
                    }
                    if constexpr (QT == 12)
                    {
                        if (tid >= 192)
                        {
                            const int r64 = tid - 192;
                            const bool is_up = r64 >= 32;
                            const int rr = is_up ? (r64 - 32) : r64;
                            const uint8_t *base = is_up ? u_exp : g_exp;
                            const uint4 hdr = *reinterpret_cast<const uint4 *>(
                                base + static_cast<size_t>(rb * 32 + rr) * row_bytes +
                                static_cast<size_t>(k) * block_bytes);
                            uint32_t p[8];
                            const uint32_t sy = hdr.y;
                            const uint32_t sz = hdr.z;
                            const uint32_t sw = hdr.w;
#pragma unroll
                            for (int sb = 0; sb < 4; ++sb)
                            {
                                const uint32_t sc = (sy >> (8 * sb)) & 63u;
                                const uint32_t mn = (sz >> (8 * sb)) & 63u;
                                const __half2 hv = __floats2half2_rn(
                                    static_cast<float>(sc), static_cast<float>(mn));
                                p[sb] = *reinterpret_cast<const uint32_t *>(&hv);
                            }
#pragma unroll
                            for (int sb = 0; sb < 4; ++sb)
                            {
                                const uint32_t hb = (sw >> (8 * sb)) & 0xffu;
                                const uint32_t prev = (sy >> (8 * sb)) & 0xffu;
                                const uint32_t cur = (sz >> (8 * sb)) & 0xffu;
                                const uint32_t sc = (hb & 15u) | ((prev >> 6) << 4);
                                const uint32_t mn = (hb >> 4) | ((cur >> 6) << 4);
                                const __half2 hv = __floats2half2_rn(
                                    static_cast<float>(sc), static_cast<float>(mn));
                                p[4 + sb] = *reinterpret_cast<const uint32_t *>(&hv);
                            }
                            *reinterpret_cast<uint4 *>(s_sch + r64 * 12) =
                                *reinterpret_cast<const uint4 *>(p);
                            *reinterpret_cast<uint4 *>(s_sch + r64 * 12 + 4) =
                                *reinterpret_cast<const uint4 *>(p + 4);
                        }
                    }
                    __syncthreads();
                    if (wt * 16 < M)
                    {
                        const uint8_t *g0 = s_buf + row_local0 * kBlockBytes;
                        const uint8_t *g1 = s_buf + row_local1 * kBlockBytes;
                        const uint8_t *u0 = s_buf + (32 + row_local0) * kBlockBytes;
                        const uint8_t *u1 = s_buf + (32 + row_local1) * kBlockBytes;
                        const uint16_t *gh0 = reinterpret_cast<const uint16_t *>(g0);
                        const uint16_t *gh1 = reinterpret_cast<const uint16_t *>(g1);
                        const uint16_t *uh0 = reinterpret_cast<const uint16_t *>(u0);
                        const uint16_t *uh1 = reinterpret_cast<const uint16_t *>(u1);
                        const float gd0 = half_bits_to_float(gh0[0]);
                        const float gm0 = half_bits_to_float(gh0[1]);
                        const float gd1 = half_bits_to_float(gh1[0]);
                        const float gm1 = half_bits_to_float(gh1[1]);
                        const float ud0 = half_bits_to_float(uh0[0]);
                        const float um0 = half_bits_to_float(uh0[1]);
                        const float ud1 = half_bits_to_float(uh1[0]);
                        const float um1 = half_bits_to_float(uh1[1]);
                        const uint32_t qh0_lo = (QT == 13)
                                                    ? *reinterpret_cast<const uint32_t *>(g0 + 16 + tig * 4)
                                                    : 0u;
                        const uint32_t qh0_hi = (QT == 13)
                                                    ? *reinterpret_cast<const uint32_t *>(g0 + 32 + tig * 4)
                                                    : 0u;
                        const uint32_t qh1_lo = (QT == 13)
                                                    ? *reinterpret_cast<const uint32_t *>(g1 + 16 + tig * 4)
                                                    : 0u;
                        const uint32_t qh1_hi = (QT == 13)
                                                    ? *reinterpret_cast<const uint32_t *>(g1 + 32 + tig * 4)
                                                    : 0u;
                        const uint32_t uqh0_lo = (QT == 13)
                                                     ? *reinterpret_cast<const uint32_t *>(u0 + 16 + tig * 4)
                                                     : 0u;
                        const uint32_t uqh0_hi = (QT == 13)
                                                     ? *reinterpret_cast<const uint32_t *>(u0 + 32 + tig * 4)
                                                     : 0u;
                        const uint32_t uqh1_lo = (QT == 13)
                                                     ? *reinterpret_cast<const uint32_t *>(u1 + 16 + tig * 4)
                                                     : 0u;
                        const uint32_t uqh1_hi = (QT == 13)
                                                     ? *reinterpret_cast<const uint32_t *>(u1 + 32 + tig * 4)
                                                     : 0u;
                        const int qs_off = (QT == 12) ? 16 : 48;
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const uint32_t g0l = *reinterpret_cast<const uint32_t *>(
                                g0 + qs_off + 32 * j + tig * 4);
                            const uint32_t g0h = *reinterpret_cast<const uint32_t *>(
                                g0 + qs_off + 32 * j + 16 + tig * 4);
                            const uint32_t g1l = *reinterpret_cast<const uint32_t *>(
                                g1 + qs_off + 32 * j + tig * 4);
                            const uint32_t g1h = *reinterpret_cast<const uint32_t *>(
                                g1 + qs_off + 32 * j + 16 + tig * 4);
                            const uint32_t u0l = *reinterpret_cast<const uint32_t *>(
                                u0 + qs_off + 32 * j + tig * 4);
                            const uint32_t u0h = *reinterpret_cast<const uint32_t *>(
                                u0 + qs_off + 32 * j + 16 + tig * 4);
                            const uint32_t u1l = *reinterpret_cast<const uint32_t *>(
                                u1 + qs_off + 32 * j + tig * 4);
                            const uint32_t u1h = *reinterpret_cast<const uint32_t *>(
                                u1 + qs_off + 32 * j + 16 + tig * 4);
                            uint32_t spg0 = 0, spg1 = 0, spu0 = 0, spu1 = 0;
                            uint2 hpg0 = make_uint2(0, 0), hpg1 = make_uint2(0, 0);
                            uint2 hpu0 = make_uint2(0, 0), hpu1 = make_uint2(0, 0);
                            if constexpr (QT == 13)
                            {
                                spg0 = *reinterpret_cast<const uint32_t *>(
                                    s_sc + row_local0 * 8 + 2 * j);
                                spg1 = *reinterpret_cast<const uint32_t *>(
                                    s_sc + row_local1 * 8 + 2 * j);
                                spu0 = *reinterpret_cast<const uint32_t *>(
                                    s_sc + (32 + row_local0) * 8 + 2 * j);
                                spu1 = *reinterpret_cast<const uint32_t *>(
                                    s_sc + (32 + row_local1) * 8 + 2 * j);
                            }
                            else if constexpr (QT == 12)
                            {
                                hpg0 = *reinterpret_cast<const uint2 *>(
                                    s_sch + row_local0 * 12 + 2 * j);
                                hpg1 = *reinterpret_cast<const uint2 *>(
                                    s_sch + row_local1 * 12 + 2 * j);
                                hpu0 = *reinterpret_cast<const uint2 *>(
                                    s_sch + (32 + row_local0) * 12 + 2 * j);
                                hpu1 = *reinterpret_cast<const uint2 *>(
                                    s_sch + (32 + row_local1) * 12 + 2 * j);
                            }
#pragma unroll
                            for (int hi = 0; hi < 2; ++hi)
                            {
                                const int b = 2 * j + hi;
                                float gs0, gmn0, gs1, gmn1, us0, umn0, us1, umn1;
                                if constexpr (QT == 13)
                                {
                                    const uint32_t pg0 = hi == 0 ? (spg0 & 0xffffu) : (spg0 >> 16);
                                    const uint32_t pg1 = hi == 0 ? (spg1 & 0xffffu) : (spg1 >> 16);
                                    const uint32_t pu0 = hi == 0 ? (spu0 & 0xffffu) : (spu0 >> 16);
                                    const uint32_t pu1 = hi == 0 ? (spu1 & 0xffffu) : (spu1 >> 16);
                                    gs0 = static_cast<float>(pg0 & 0xffu);
                                    gmn0 = static_cast<float>(pg0 >> 8);
                                    gs1 = static_cast<float>(pg1 & 0xffu);
                                    gmn1 = static_cast<float>(pg1 >> 8);
                                    us0 = static_cast<float>(pu0 & 0xffu);
                                    umn0 = static_cast<float>(pu0 >> 8);
                                    us1 = static_cast<float>(pu1 & 0xffu);
                                    umn1 = static_cast<float>(pu1 >> 8);
                                }
                                else if constexpr (QT == 12)
                                {
                                    const uint32_t hg0 = hi == 0 ? hpg0.x : hpg0.y;
                                    const uint32_t hg1 = hi == 0 ? hpg1.x : hpg1.y;
                                    const uint32_t hu0 = hi == 0 ? hpu0.x : hpu0.y;
                                    const uint32_t hu1 = hi == 0 ? hpu1.x : hpu1.y;
                                    const float2 fg0 = __half22float2(
                                        *reinterpret_cast<const __half2 *>(&hg0));
                                    const float2 fg1 = __half22float2(
                                        *reinterpret_cast<const __half2 *>(&hg1));
                                    const float2 fu0 = __half22float2(
                                        *reinterpret_cast<const __half2 *>(&hu0));
                                    const float2 fu1 = __half22float2(
                                        *reinterpret_cast<const __half2 *>(&hu1));
                                    gs0 = fg0.x; gmn0 = fg0.y;
                                    gs1 = fg1.x; gmn1 = fg1.y;
                                    us0 = fu0.x; umn0 = fu0.y;
                                    us1 = fu1.x; umn1 = fu1.y;
                                }
                                else
                                {
                                    decode_k4_scale_min(g0 + 4, b, gs0, gmn0);
                                    decode_k4_scale_min(g1 + 4, b, gs1, gmn1);
                                    decode_k4_scale_min(u0 + 4, b, us0, umn0);
                                    decode_k4_scale_min(u1 + 4, b, us1, umn1);
                                }
                                uint32_t ag0 = (hi == 0) ? (g0l & 0x0F0F0F0Fu)
                                                         : ((g0l >> 4) & 0x0F0F0F0Fu);
                                uint32_t ag2 = (hi == 0) ? (g0h & 0x0F0F0F0Fu)
                                                         : ((g0h >> 4) & 0x0F0F0F0Fu);
                                uint32_t ag1 = (hi == 0) ? (g1l & 0x0F0F0F0Fu)
                                                         : ((g1l >> 4) & 0x0F0F0F0Fu);
                                uint32_t ag3 = (hi == 0) ? (g1h & 0x0F0F0F0Fu)
                                                         : ((g1h >> 4) & 0x0F0F0F0Fu);
                                uint32_t au0 = (hi == 0) ? (u0l & 0x0F0F0F0Fu)
                                                         : ((u0l >> 4) & 0x0F0F0F0Fu);
                                uint32_t au2 = (hi == 0) ? (u0h & 0x0F0F0F0Fu)
                                                         : ((u0h >> 4) & 0x0F0F0F0Fu);
                                uint32_t au1 = (hi == 0) ? (u1l & 0x0F0F0F0Fu)
                                                         : ((u1l >> 4) & 0x0F0F0F0Fu);
                                uint32_t au3 = (hi == 0) ? (u1h & 0x0F0F0F0Fu)
                                                         : ((u1h >> 4) & 0x0F0F0F0Fu);
                                if constexpr (QT == 13)
                                {
                                    ag0 |= (((qh0_lo >> b) & 0x01010101u) << 4);
                                    ag2 |= (((qh0_hi >> b) & 0x01010101u) << 4);
                                    ag1 |= (((qh1_lo >> b) & 0x01010101u) << 4);
                                    ag3 |= (((qh1_hi >> b) & 0x01010101u) << 4);
                                    au0 |= (((uqh0_lo >> b) & 0x01010101u) << 4);
                                    au2 |= (((uqh0_hi >> b) & 0x01010101u) << 4);
                                    au1 |= (((uqh1_lo >> b) & 0x01010101u) << 4);
                                    au3 |= (((uqh1_hi >> b) & 0x01010101u) << 4);
                                }
                                const int slot = (b + g) & 7;
#pragma unroll
                                for (int nt = 0; nt < 2; ++nt)
                                {
                                    const int t_in = wt * 16 + nt * 8 + g;
                                    const int t0 = wt * 16 + nt * 8 + 2 * tig;
                                    const int xoff =
                                        (tig * 8) ^ (((b >> 2) & 1) << 4);
                                    const uint2 xv = *reinterpret_cast<const uint2 *>(
                                        s_xq + t_in * XQ_STRIDE + slot * 32 + xoff);
                                    const int tp = t0 >> 1;
                                    const int didx = tp * 16 + ((b ^ (tp & 7)) * 2);
                                    const float2 dx =
                                        *reinterpret_cast<const float2 *>(&s_dx[didx]);
                                    const float2 sx =
                                        *reinterpret_cast<const float2 *>(&s_sx[didx]);
                                    const float xs0 = sx.x;
                                    const float xs1 = sx.y;
                                    int32_t dg[4] = {0, 0, 0, 0};
                                    int32_t du[4] = {0, 0, 0, 0};
                                    mma_s8_m16n8k32(dg, ag0, ag1, ag2, ag3, xv.x, xv.y);
                                    mma_s8_m16n8k32(du, au0, au1, au2, au3, xv.x, xv.y);
                                    acc_g[nt][0] = fmaf(gd0 * gs0 * dx.x, static_cast<float>(dg[0]),
                                                        fmaf(-gm0 * gmn0, xs0, acc_g[nt][0]));
                                    acc_g[nt][1] = fmaf(gd0 * gs0 * dx.y, static_cast<float>(dg[1]),
                                                        fmaf(-gm0 * gmn0, xs1, acc_g[nt][1]));
                                    acc_g[nt][2] = fmaf(gd1 * gs1 * dx.x, static_cast<float>(dg[2]),
                                                        fmaf(-gm1 * gmn1, xs0, acc_g[nt][2]));
                                    acc_g[nt][3] = fmaf(gd1 * gs1 * dx.y, static_cast<float>(dg[3]),
                                                        fmaf(-gm1 * gmn1, xs1, acc_g[nt][3]));
                                    acc_u[nt][0] = fmaf(ud0 * us0 * dx.x, static_cast<float>(du[0]),
                                                        fmaf(-um0 * umn0, xs0, acc_u[nt][0]));
                                    acc_u[nt][1] = fmaf(ud0 * us0 * dx.y, static_cast<float>(du[1]),
                                                        fmaf(-um0 * umn0, xs1, acc_u[nt][1]));
                                    acc_u[nt][2] = fmaf(ud1 * us1 * dx.x, static_cast<float>(du[2]),
                                                        fmaf(-um1 * umn1, xs0, acc_u[nt][2]));
                                    acc_u[nt][3] = fmaf(ud1 * us1 * dx.y, static_cast<float>(du[3]),
                                                        fmaf(-um1 * umn1, xs1, acc_u[nt][3]));
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
                float *s_acts = reinterpret_cast<float *>(s_xq);
                if (wt * 16 < M)
                {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                    {
                        const int t0 = wt * 16 + nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        if (t0 < M)
                        {
                            s_acts[t0 * 36 + row_local0] =
                                (acc_g[nt][0] * sigmoidf_dev(acc_g[nt][0])) * acc_u[nt][0];
                            s_acts[t0 * 36 + row_local1] =
                                (acc_g[nt][2] * sigmoidf_dev(acc_g[nt][2])) * acc_u[nt][2];
                        }
                        if (t1 < M)
                        {
                            s_acts[t1 * 36 + row_local0] =
                                (acc_g[nt][1] * sigmoidf_dev(acc_g[nt][1])) * acc_u[nt][1];
                            s_acts[t1 * 36 + row_local1] =
                                (acc_g[nt][3] * sigmoidf_dev(acc_g[nt][3])) * acc_u[nt][3];
                        }
                    }
                }
                __syncthreads();
                for (int task = warp; task < M; task += 8)
                {
                    const int m = task;
                    const int src = expert_src[base_slot + m];
                    write_q8_block_from_warp(s_acts[m * 36 + lane], lane,
                                             acts_q8 + static_cast<size_t>(src) * blocks_per_rank + rb);
                }
                __syncthreads();
            }
#else
            (void)gate_exps; (void)up_exps; (void)xq; (void)offsets; (void)expert_src;
            (void)acts_q8; (void)chunks; (void)F; (void)split_rank; (void)tile_offsets;
#endif
        }

        template <int QT>
        __global__ void __launch_bounds__(256, 2) moe_down_tc_kernel(
            const uint8_t *__restrict__ down_exps, const Q81Block *__restrict__ acts_q8,
            const int32_t *__restrict__ offsets, const int32_t *__restrict__ expert_src,
            float *__restrict__ pair_out, int F, int N, int split_rank)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int MAXM = (QT == 13) ? 64 : 48;
            constexpr int TG_TOK = (QT == 13) ? 16 : (MAXM / 2);
            constexpr int NTILES = TG_TOK / 8;
            constexpr int XQ_STRIDE = 256;
            const int e = static_cast<int>(blockIdx.y);
            const int start = offsets[e];
            const int end = offsets[e + 1];
            if (start >= end)
                return;
            const int act_blocks = 8;
            const int block_bytes = (QT == 13) ? 176 : 210;
            const size_t expert_bytes = static_cast<size_t>(block_bytes) * static_cast<size_t>(N);
            const int row_base = static_cast<int>(blockIdx.x) * 64;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int wr = (QT == 13) ? (warp >> 2) : (warp >> 1);
            const int tg = (QT == 13) ? (warp & 3) : (warp & 1);
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const uint8_t *eptr = down_exps + static_cast<size_t>(e) * expert_bytes;
            constexpr int SW_STRIDE = (QT == 13) ? 176 : 240;
            __shared__ __align__(16) uint8_t sw[64 * SW_STRIDE];
            __shared__ __align__(16) int8_t s_xq[MAXM * XQ_STRIDE];
            __shared__ __align__(16) float s_dx[8 * MAXM];
            __shared__ __align__(16) float s_sx[8 * MAXM];
            __shared__ int s_src[MAXM];
            if constexpr (QT == 13)
            {
                constexpr int U4_PER_ROW = 176 / 16;
                for (int idx = tid; idx < 64 * U4_PER_ROW; idx += 256)
                {
                    const int r = idx / U4_PER_ROW;
                    const int seg = idx - r * U4_PER_ROW;
                    *reinterpret_cast<uint4 *>(sw + r * SW_STRIDE + seg * 16) =
                        *reinterpret_cast<const uint4 *>(
                            eptr + static_cast<size_t>(row_base + r) * 176 + seg * 16);
                }
            }
            else
            {
                constexpr int W_PER_ROW = 52;
                for (int idx = tid; idx < 64 * W_PER_ROW; idx += 256)
                {
                    const int r = idx / W_PER_ROW;
                    const int wi = idx - r * W_PER_ROW;
                    const uint8_t *src =
                        eptr + static_cast<size_t>(row_base + r) * 210 + wi * 4;
                    *reinterpret_cast<uint32_t *>(sw + r * SW_STRIDE + wi * 4) = load_u32_unaligned2(src);
                }
                if (tid < 64)
                {
                    const uint8_t *src =
                        eptr + static_cast<size_t>(row_base + tid) * 210 + 208;
                    sw[tid * SW_STRIDE + 208] = src[0];
                    sw[tid * SW_STRIDE + 209] = src[1];
                }
            }
            __syncthreads();
            for (int m0 = 0; m0 < end - start; m0 += MAXM)
            {
                const int M = min(MAXM, end - start - m0);
                const int base_slot = start + m0;
                for (int idx = tid; idx < M * 8; idx += 256)
                {
                    const int t_loc = idx >> 3;
                    const int b = idx & 7;
                    const int bs = (b + t_loc) & 7;
                    uint8_t *cb = reinterpret_cast<uint8_t *>(
                        s_xq + t_loc * XQ_STRIDE + bs * 32);
                    const int sw = ((b >> 2) & 1) << 4;
                    const int src = expert_src[base_slot + t_loc];
                    if (b == 0)
                        s_src[t_loc] = src;
                    const Q81Block *qb = acts_q8 + static_cast<size_t>(src) * act_blocks + b;
                    const uint32_t *w = reinterpret_cast<const uint32_t *>(qb->qs);
                    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                    const uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
                    *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(w0, w4, w1, w5);
                    *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                        make_uint4(w2, w6, w3, w7);
                    const float dx = half_bits_to_float(qb->d);
                    const int tp = t_loc >> 1;
                    const int didx = tp * 16 + ((b ^ (tp & 7)) * 2) + (t_loc & 1);
                    s_dx[didx] = dx;
                    if constexpr (QT == 13)
                    {
                        int qsum = __dp4a(0x01010101, static_cast<int>(w0), 0);
                        qsum = __dp4a(0x01010101, static_cast<int>(w1), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w2), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w3), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w4), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w5), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w6), qsum);
                        qsum = __dp4a(0x01010101, static_cast<int>(w7), qsum);
                        s_sx[didx] = dx * static_cast<float>(qsum);
                    }
                }
                __syncthreads();
                if (tg * TG_TOK < M)
                {
                    if constexpr (QT == 13)
                    {
                        const uint8_t *w0p = sw + (wr * 32 + g) * SW_STRIDE;
                        const uint8_t *w1p = sw + (wr * 32 + g + 8) * SW_STRIDE;
                        const uint8_t *w2p = sw + (wr * 32 + g + 16) * SW_STRIDE;
                        const uint8_t *w3p = sw + (wr * 32 + g + 24) * SW_STRIDE;
                        const uint32_t meta0 = *reinterpret_cast<const uint32_t *>(w0p);
                        const uint32_t meta1 = *reinterpret_cast<const uint32_t *>(w1p);
                        const uint32_t meta2 = *reinterpret_cast<const uint32_t *>(w2p);
                        const uint32_t meta3 = *reinterpret_cast<const uint32_t *>(w3p);
                        const float d0_all = half_bits_to_float(static_cast<uint16_t>(meta0 & 0xffffu));
                        const float m0_all = half_bits_to_float(static_cast<uint16_t>(meta0 >> 16));
                        const float d1_all = half_bits_to_float(static_cast<uint16_t>(meta1 & 0xffffu));
                        const float m1_all = half_bits_to_float(static_cast<uint16_t>(meta1 >> 16));
                        const float d2_all = half_bits_to_float(static_cast<uint16_t>(meta2 & 0xffffu));
                        const float m2_all = half_bits_to_float(static_cast<uint16_t>(meta2 >> 16));
                        const float d3_all = half_bits_to_float(static_cast<uint16_t>(meta3 & 0xffffu));
                        const float m3_all = half_bits_to_float(static_cast<uint16_t>(meta3 >> 16));
                        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t *>(w0p + 16 + tig * 4);
                        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t *>(w0p + 32 + tig * 4);
                        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t *>(w1p + 16 + tig * 4);
                        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t *>(w1p + 32 + tig * 4);
                        const uint32_t qh2_lo = *reinterpret_cast<const uint32_t *>(w2p + 16 + tig * 4);
                        const uint32_t qh2_hi = *reinterpret_cast<const uint32_t *>(w2p + 32 + tig * 4);
                        const uint32_t qh3_lo = *reinterpret_cast<const uint32_t *>(w3p + 16 + tig * 4);
                        const uint32_t qh3_hi = *reinterpret_cast<const uint32_t *>(w3p + 32 + tig * 4);
                        const uint32_t sc0r0 = *reinterpret_cast<const uint32_t *>(w0p + 4);
                        const uint32_t sc0r1 = *reinterpret_cast<const uint32_t *>(w0p + 8);
                        const uint32_t sc0r2 = *reinterpret_cast<const uint32_t *>(w0p + 12);
                        const uint32_t sc1r0 = *reinterpret_cast<const uint32_t *>(w1p + 4);
                        const uint32_t sc1r1 = *reinterpret_cast<const uint32_t *>(w1p + 8);
                        const uint32_t sc1r2 = *reinterpret_cast<const uint32_t *>(w1p + 12);
                        const uint32_t sc2r0 = *reinterpret_cast<const uint32_t *>(w2p + 4);
                        const uint32_t sc2r1 = *reinterpret_cast<const uint32_t *>(w2p + 8);
                        const uint32_t sc2r2 = *reinterpret_cast<const uint32_t *>(w2p + 12);
                        const uint32_t sc3r0 = *reinterpret_cast<const uint32_t *>(w3p + 4);
                        const uint32_t sc3r1 = *reinterpret_cast<const uint32_t *>(w3p + 8);
                        const uint32_t sc3r2 = *reinterpret_cast<const uint32_t *>(w3p + 12);
                        float acc0[NTILES][4];
                        float acc1[NTILES][4];
#pragma unroll
                        for (int ni = 0; ni < NTILES; ++ni)
#pragma unroll
                            for (int nj = 0; nj < 4; ++nj)
                            {
                                acc0[ni][nj] = 0.0f;
                                acc1[ni][nj] = 0.0f;
                            }
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const uint32_t w0l = *reinterpret_cast<const uint32_t *>(
                                w0p + 48 + 32 * j + tig * 4);
                            const uint32_t w0h = *reinterpret_cast<const uint32_t *>(
                                w0p + 48 + 32 * j + 16 + tig * 4);
                            const uint32_t w1l = *reinterpret_cast<const uint32_t *>(
                                w1p + 48 + 32 * j + tig * 4);
                            const uint32_t w1h = *reinterpret_cast<const uint32_t *>(
                                w1p + 48 + 32 * j + 16 + tig * 4);
                            const uint32_t w2l = *reinterpret_cast<const uint32_t *>(
                                w2p + 48 + 32 * j + tig * 4);
                            const uint32_t w2h = *reinterpret_cast<const uint32_t *>(
                                w2p + 48 + 32 * j + 16 + tig * 4);
                            const uint32_t w3l = *reinterpret_cast<const uint32_t *>(
                                w3p + 48 + 32 * j + tig * 4);
                            const uint32_t w3h = *reinterpret_cast<const uint32_t *>(
                                w3p + 48 + 32 * j + 16 + tig * 4);
#pragma unroll
                            for (int hi = 0; hi < 2; ++hi)
                            {
                                const int b = 2 * j + hi;
                                float s0, mn0, s1, mn1, s2, mn2, s3, mn3;
                                if (b < 4)
                                {
                                    const int sh = 8 * b;
                                    s0 = static_cast<float>((sc0r0 >> sh) & 63u);
                                    mn0 = static_cast<float>((sc0r1 >> sh) & 63u);
                                    s1 = static_cast<float>((sc1r0 >> sh) & 63u);
                                    mn1 = static_cast<float>((sc1r1 >> sh) & 63u);
                                    s2 = static_cast<float>((sc2r0 >> sh) & 63u);
                                    mn2 = static_cast<float>((sc2r1 >> sh) & 63u);
                                    s3 = static_cast<float>((sc3r0 >> sh) & 63u);
                                    mn3 = static_cast<float>((sc3r1 >> sh) & 63u);
                                }
                                else
                                {
                                    const int sh = 8 * (b - 4);
                                    const uint32_t h0b = (sc0r2 >> sh) & 0xffu;
                                    const uint32_t p0b = (sc0r0 >> sh) & 0xffu;
                                    const uint32_t c0b = (sc0r1 >> sh) & 0xffu;
                                    const uint32_t h1b = (sc1r2 >> sh) & 0xffu;
                                    const uint32_t p1b = (sc1r0 >> sh) & 0xffu;
                                    const uint32_t c1b = (sc1r1 >> sh) & 0xffu;
                                    const uint32_t h2b = (sc2r2 >> sh) & 0xffu;
                                    const uint32_t p2b = (sc2r0 >> sh) & 0xffu;
                                    const uint32_t c2b = (sc2r1 >> sh) & 0xffu;
                                    const uint32_t h3b = (sc3r2 >> sh) & 0xffu;
                                    const uint32_t p3b = (sc3r0 >> sh) & 0xffu;
                                    const uint32_t c3b = (sc3r1 >> sh) & 0xffu;
                                    s0 = static_cast<float>((h0b & 0x0fu) | ((p0b >> 6) << 4));
                                    mn0 = static_cast<float>((h0b >> 4) | ((c0b >> 6) << 4));
                                    s1 = static_cast<float>((h1b & 0x0fu) | ((p1b >> 6) << 4));
                                    mn1 = static_cast<float>((h1b >> 4) | ((c1b >> 6) << 4));
                                    s2 = static_cast<float>((h2b & 0x0fu) | ((p2b >> 6) << 4));
                                    mn2 = static_cast<float>((h2b >> 4) | ((c2b >> 6) << 4));
                                    s3 = static_cast<float>((h3b & 0x0fu) | ((p3b >> 6) << 4));
                                    mn3 = static_cast<float>((h3b >> 4) | ((c3b >> 6) << 4));
                                }
                                uint32_t a0 = (hi == 0) ? (w0l & 0x0F0F0F0Fu)
                                                        : ((w0l >> 4) & 0x0F0F0F0Fu);
                                uint32_t a2 = (hi == 0) ? (w0h & 0x0F0F0F0Fu)
                                                        : ((w0h >> 4) & 0x0F0F0F0Fu);
                                uint32_t a1 = (hi == 0) ? (w1l & 0x0F0F0F0Fu)
                                                        : ((w1l >> 4) & 0x0F0F0F0Fu);
                                uint32_t a3 = (hi == 0) ? (w1h & 0x0F0F0F0Fu)
                                                        : ((w1h >> 4) & 0x0F0F0F0Fu);
                                uint32_t c0 = (hi == 0) ? (w2l & 0x0F0F0F0Fu)
                                                        : ((w2l >> 4) & 0x0F0F0F0Fu);
                                uint32_t c2 = (hi == 0) ? (w2h & 0x0F0F0F0Fu)
                                                        : ((w2h >> 4) & 0x0F0F0F0Fu);
                                uint32_t c1 = (hi == 0) ? (w3l & 0x0F0F0F0Fu)
                                                        : ((w3l >> 4) & 0x0F0F0F0Fu);
                                uint32_t c3 = (hi == 0) ? (w3h & 0x0F0F0F0Fu)
                                                        : ((w3h >> 4) & 0x0F0F0F0Fu);
                                a0 |= (((qh0_lo >> b) & 0x01010101u) << 4);
                                a2 |= (((qh0_hi >> b) & 0x01010101u) << 4);
                                a1 |= (((qh1_lo >> b) & 0x01010101u) << 4);
                                a3 |= (((qh1_hi >> b) & 0x01010101u) << 4);
                                c0 |= (((qh2_lo >> b) & 0x01010101u) << 4);
                                c2 |= (((qh2_hi >> b) & 0x01010101u) << 4);
                                c1 |= (((qh3_lo >> b) & 0x01010101u) << 4);
                                c3 |= (((qh3_hi >> b) & 0x01010101u) << 4);
                                const int slot = (b + g) & 7;
#pragma unroll
                                for (int nt = 0; nt < NTILES; ++nt)
                                {
                                    const int tb = tg * TG_TOK + nt * 8;
                                    const int t_in = tb + g;
                                    const int t0 = tb + 2 * tig;
                                    const int xoff =
                                        (tig * 8) ^ (((b >> 2) & 1) << 4);
                                    const uint2 xv = *reinterpret_cast<const uint2 *>(
                                        s_xq + t_in * XQ_STRIDE + slot * 32 + xoff);
                                    const int tp = t0 >> 1;
                                    const int didx = tp * 16 + ((b ^ (tp & 7)) * 2);
                                    const float2 dx =
                                        *reinterpret_cast<const float2 *>(&s_dx[didx]);
                                    const float2 sx =
                                        *reinterpret_cast<const float2 *>(&s_sx[didx]);
                                    const float xs0 = sx.x;
                                    const float xs1 = sx.y;
                                    int32_t d[4] = {0, 0, 0, 0};
                                    mma_s8_m16n8k32(d, a0, a1, a2, a3, xv.x, xv.y);
                                    acc0[nt][0] = fmaf(d0_all * s0 * dx.x, static_cast<float>(d[0]),
                                                       fmaf(-m0_all * mn0, xs0, acc0[nt][0]));
                                    acc0[nt][1] = fmaf(d0_all * s0 * dx.y, static_cast<float>(d[1]),
                                                       fmaf(-m0_all * mn0, xs1, acc0[nt][1]));
                                    acc0[nt][2] = fmaf(d1_all * s1 * dx.x, static_cast<float>(d[2]),
                                                       fmaf(-m1_all * mn1, xs0, acc0[nt][2]));
                                    acc0[nt][3] = fmaf(d1_all * s1 * dx.y, static_cast<float>(d[3]),
                                                       fmaf(-m1_all * mn1, xs1, acc0[nt][3]));
                                    int32_t d2[4] = {0, 0, 0, 0};
                                    mma_s8_m16n8k32(d2, c0, c1, c2, c3, xv.x, xv.y);
                                    acc1[nt][0] = fmaf(d2_all * s2 * dx.x, static_cast<float>(d2[0]),
                                                       fmaf(-m2_all * mn2, xs0, acc1[nt][0]));
                                    acc1[nt][1] = fmaf(d2_all * s2 * dx.y, static_cast<float>(d2[1]),
                                                       fmaf(-m2_all * mn2, xs1, acc1[nt][1]));
                                    acc1[nt][2] = fmaf(d3_all * s3 * dx.x, static_cast<float>(d2[2]),
                                                       fmaf(-m3_all * mn3, xs0, acc1[nt][2]));
                                    acc1[nt][3] = fmaf(d3_all * s3 * dx.y, static_cast<float>(d2[3]),
                                                       fmaf(-m3_all * mn3, xs1, acc1[nt][3]));
                                }
                            }
                        }
                        const int rowA0 = row_base + wr * 32 + g;
                        const int rowB0 = rowA0 + 16;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt)
                        {
                            const int t0 = tg * TG_TOK + nt * 8 + 2 * tig;
                            const int t1 = t0 + 1;
                            if (t0 < M)
                            {
                                const int src = s_src[t0];
                                pair_out[static_cast<size_t>(src) * N + rowA0] = acc0[nt][0];
                                pair_out[static_cast<size_t>(src) * N + rowA0 + 8] = acc0[nt][2];
                                pair_out[static_cast<size_t>(src) * N + rowB0] = acc1[nt][0];
                                pair_out[static_cast<size_t>(src) * N + rowB0 + 8] = acc1[nt][2];
                            }
                            if (t1 < M)
                            {
                                const int src = s_src[t1];
                                pair_out[static_cast<size_t>(src) * N + rowA0] = acc0[nt][1];
                                pair_out[static_cast<size_t>(src) * N + rowA0 + 8] = acc0[nt][3];
                                pair_out[static_cast<size_t>(src) * N + rowB0] = acc1[nt][1];
                                pair_out[static_cast<size_t>(src) * N + rowB0 + 8] = acc1[nt][3];
                            }
                        }
                    }
                    else
                    {
                    const uint8_t *w0p = sw + (wr * 16 + g) * SW_STRIDE;
                    const uint8_t *w1p = sw + (wr * 16 + g + 8) * SW_STRIDE;
                    const uint16_t *h0 = reinterpret_cast<const uint16_t *>(w0p);
                    const uint16_t *h1 = reinterpret_cast<const uint16_t *>(w1p);
                    float acc[NTILES][4];
#pragma unroll
                    for (int ni = 0; ni < NTILES; ++ni)
#pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            acc[ni][nj] = 0.0f;
                        const float d0_all = half_bits_to_float(h0[104]);
                        const float d1_all = half_bits_to_float(h1[104]);
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                        {
                            const uint2 scw0 = *reinterpret_cast<const uint2 *>(
                                w0p + 192 + 8 * n);
                            const uint2 scw1 = *reinterpret_cast<const uint2 *>(
                                w1p + 192 + 8 * n);
#pragma unroll
                            for (int half16 = 0; half16 < 2; ++half16)
                            {
                                const int l0 = half16 * 16;
                                const uint32_t qh0 = *reinterpret_cast<const uint32_t *>(
                                    w0p + 128 + 32 * n + l0 + tig * 4);
                                const uint32_t qh1 = *reinterpret_cast<const uint32_t *>(
                                    w1p + 128 + 32 * n + l0 + tig * 4);
                                const uint32_t ql0a = *reinterpret_cast<const uint32_t *>(
                                    w0p + 64 * n + l0 + tig * 4);
                                const uint32_t ql0b = *reinterpret_cast<const uint32_t *>(
                                    w0p + 64 * n + 32 + l0 + tig * 4);
                                const uint32_t ql1a = *reinterpret_cast<const uint32_t *>(
                                    w1p + 64 * n + l0 + tig * 4);
                                const uint32_t ql1b = *reinterpret_cast<const uint32_t *>(
                                    w1p + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                                for (int qid = 0; qid < 4; ++qid)
                                {
                                    const int sub = 8 * n + 2 * qid + half16;
                                    const int b32 = sub >> 1;
                                    const int sidx = 2 * qid + half16;
                                    const uint32_t sw0 = (sidx < 4) ? scw0.x : scw0.y;
                                    const uint32_t sw1 = (sidx < 4) ? scw1.x : scw1.y;
                                    const int bsh = 8 * (sidx & 3);
                                    const float sv0 = static_cast<float>(
                                        static_cast<int8_t>((sw0 >> bsh) & 0xffu));
                                    const float sv1 = static_cast<float>(
                                        static_cast<int8_t>((sw1 >> bsh) & 0xffu));
                                    const float dw0 = d0_all * sv0;
                                    const float dw1 = d1_all * sv1;
                                    const uint32_t src0 = (qid & 1) ? ql0b : ql0a;
                                    const uint32_t src1 = (qid & 1) ? ql1b : ql1a;
                                    const uint32_t lo0 =
                                        (qid < 2) ? (src0 & 0x0F0F0F0Fu)
                                                  : ((src0 >> 4) & 0x0F0F0F0Fu);
                                    const uint32_t lo1 =
                                        (qid < 2) ? (src1 & 0x0F0F0F0Fu)
                                                  : ((src1 >> 4) & 0x0F0F0F0Fu);
                                    const uint32_t a0 = static_cast<uint32_t>(__vsub4(
                                        static_cast<int>(lo0 | (((qh0 >> (2 * qid)) &
                                                                 0x03030303u)
                                                                << 4)),
                                        0x20202020));
                                    const uint32_t a1 = static_cast<uint32_t>(__vsub4(
                                        static_cast<int>(lo1 | (((qh1 >> (2 * qid)) &
                                                                 0x03030303u)
                                                                << 4)),
                                        0x20202020));
                                    const int slot = (b32 + g) & 7;
#pragma unroll
                                    for (int nt = 0; nt < NTILES; ++nt)
                                    {
                                        const int tb = tg * TG_TOK + nt * 8;
                                        const int t_in = tb + g;
                                        const int t0 = tb + 2 * tig;
                                        const int xoff =
                                            (tig * 8) ^ (((b32 >> 2) & 1) << 4);
                                        const uint2 xv = *reinterpret_cast<const uint2 *>(
                                            s_xq + t_in * XQ_STRIDE + slot * 32 + xoff);
                                        const uint32_t bword = (half16 == 0) ? xv.x : xv.y;
                                        const int tp = t0 >> 1;
                                        const int didx = tp * 16 + ((b32 ^ (tp & 7)) * 2);
                                        const float2 dx =
                                            *reinterpret_cast<const float2 *>(&s_dx[didx]);
                                        int32_t d[4] = {0, 0, 0, 0};
                                        mma_s8_m16n8k16(d, a0, a1, bword);
                                        acc[nt][0] = fmaf(dw0 * dx.x, static_cast<float>(d[0]),
                                                          acc[nt][0]);
                                        acc[nt][1] = fmaf(dw0 * dx.y, static_cast<float>(d[1]),
                                                          acc[nt][1]);
                                        acc[nt][2] = fmaf(dw1 * dx.x, static_cast<float>(d[2]),
                                                          acc[nt][2]);
                                        acc[nt][3] = fmaf(dw1 * dx.y, static_cast<float>(d[3]),
                                                          acc[nt][3]);
                                    }
                                }
                            }
                        }
                        const int row0 = row_base + wr * 16 + g;
                        const int row1 = row0 + 8;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt)
                        {
                            const int t0 = tg * TG_TOK + nt * 8 + 2 * tig;
                            const int t1 = t0 + 1;
                            if (t0 < M)
                            {
                                const int src = s_src[t0];
                                pair_out[static_cast<size_t>(src) * N + row0] = acc[nt][0];
                                pair_out[static_cast<size_t>(src) * N + row1] = acc[nt][2];
                            }
                            if (t1 < M)
                            {
                                const int src = s_src[t1];
                                pair_out[static_cast<size_t>(src) * N + row0] = acc[nt][1];
                                pair_out[static_cast<size_t>(src) * N + row1] = acc[nt][3];
                            }
                        }
                    }
                }
                __syncthreads();
            }
#else
            (void)down_exps; (void)acts_q8; (void)offsets; (void)expert_src;
            (void)pair_out; (void)F; (void)N; (void)split_rank;
#endif
        }

    } // namespace

    void moe_expert_gate_up_batch(int quant, const void *gate_exps, const void *up_exps,
                                  const Q81 *xq, const int32_t *ids, Q81 *acts_q8, int device,
                                  cudaStream_t stream, int T, int split_rank)
    {
        (void)quant; (void)gate_exps; (void)up_exps; (void)xq; (void)ids; (void)acts_q8;
        (void)device; (void)stream; (void)T; (void)split_rank;
        throw std::logic_error("moe_expert_gate_up_batch: use grouped path");
    }

    void moe_expert_down_batch(int quant, const void *down_exps, const Q81 *acts_q8,
                               const int32_t *ids, const float *weights, const float *shared_out,
                               const float *sg_out, float *y, int device, cudaStream_t stream,
                               int T, int split_rank, int include_shared)
    {
        (void)quant; (void)down_exps; (void)acts_q8; (void)ids; (void)weights; (void)shared_out;
        (void)sg_out; (void)y; (void)device; (void)stream; (void)T; (void)split_rank;
        (void)include_shared;
        throw std::logic_error("moe_expert_down_batch: use grouped path");
    }

    void moe_csr(const int32_t *ids, int32_t *offsets, int32_t *expert_src, int T, int device,
                 cudaStream_t stream, int32_t *tile_offsets)
    {
        DeviceGuard guard(device, "moe_csr");
        moe_csr_kernel<<<1, 256, 0, stream>>>(ids, offsets, expert_src, T, tile_offsets);
        QWEN4_CHECK(cudaGetLastError(), "moe_csr launch", device);
    }

    void moe_expert_gate_up_grouped(int quant, const void *gate_exps, const void *up_exps,
                                    const Q81 *xq, const int32_t *offsets,
                                    const int32_t *expert_src, Q81 *acts_q8, int device,
                                    cudaStream_t stream, int split_rank,
                                    const int32_t *tile_offsets)
    {
        constexpr int F = kExpertFfn;
        constexpr int chunks = kHidden / 256;
        DeviceGuard guard(device, "moe_expert_gate_up_grouped");
        const int expert_rows = split_rank >= 0 ? F / 2 : F;
        const dim3 grid(expert_rows / 32, 512);
        if (quant == 12)
            moe_gate_up_tc3_kernel<12><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, offsets, expert_src, acts_q8, chunks,
                F, split_rank, tile_offsets);
        else if (quant == 13)
            moe_gate_up_tc3_kernel<13><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, offsets, expert_src, acts_q8, chunks,
                F, split_rank, tile_offsets);
        else
            throw std::invalid_argument("moe_expert_gate_up_grouped: unsupported quant type");
        QWEN4_CHECK(cudaGetLastError(), "moe_expert_gate_up_grouped launch", device);
    }

    void moe_expert_down_grouped(int quant, const void *down_exps, const Q81 *acts_q8,
                                 const int32_t *offsets, const int32_t *expert_src, float *pair_out,
                                 int device, cudaStream_t stream, int split_rank)
    {
        constexpr int F = kExpertFfn;
        constexpr int N = kHidden;
        DeviceGuard guard(device, "moe_expert_down_grouped");
        const dim3 grid((N + 63) / 64, kExperts);
        if (quant == 13)
            moe_down_tc_kernel<13><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, offsets, expert_src, pair_out, F,
                N, split_rank);
        else if (quant == 14)
            moe_down_tc_kernel<14><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, offsets, expert_src, pair_out, F,
                N, split_rank);
        else
            throw std::invalid_argument("moe_expert_down_grouped: unsupported quant type");
        QWEN4_CHECK(cudaGetLastError(), "moe_expert_down_grouped launch", device);
    }

    void moe_slot_reduce(const float *pair_out, const float *weights, const float *shared_out,
                         const float *sg_out, float *y, int N, int T, int include_shared,
                         int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "moe_slot_reduce");
        if ((N & 3) == 0)
        {
            const dim3 grid((N / 4 + 255) / 256, T);
            moe_slot_reduce_vec4_kernel<<<grid, 256, 0, stream>>>(
                pair_out, weights, shared_out, sg_out, y, N, T, include_shared);
        }
        else
        {
            const dim3 grid((N + 255) / 256, T);
            moe_slot_reduce_kernel<<<grid, 256, 0, stream>>>(
                pair_out, weights, shared_out, sg_out, y, N, T, include_shared);
        }
        QWEN4_CHECK(cudaGetLastError(), "moe_slot_reduce launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
