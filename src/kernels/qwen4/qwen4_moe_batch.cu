// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_moe_device.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        __global__ void moe_csr_kernel(const int32_t *__restrict__ ids,
                                       int32_t *__restrict__ offsets,
                                       int32_t *__restrict__ expert_src,
                                       int32_t *__restrict__ slot_dest, int T)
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
                for (int e = 0; e < 256; ++e)
                {
                    offsets[e] = off;
                    off += counts[e];
                }
                offsets[256] = off;
            }
            __syncthreads();
            if (tid < 256)
                cursor[tid] = offsets[tid];
            __syncthreads();
            for (int s = tid; s < total; s += 256)
            {
                const int e = ids[s];
                const int dest = atomicAdd(&cursor[e], 1);
                slot_dest[s] = dest;
                expert_src[dest] = s;
            }
        }

        __global__ void moe_act_stats_kernel(const Q81Block *__restrict__ acts_q8, int slots,
                                             int blocks, int32_t *__restrict__ stats)
        {
            const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
            const int total = slots * blocks;
            if (idx >= total)
                return;
            const int *u = reinterpret_cast<const int *>(acts_q8[idx].qs);
            int sum = 0, c0 = 0, c1 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
            {
                sum = __dp4a(0x01010101, u[wi], sum);
                c0 = __dp4a(static_cast<int>(0xE0E0E0E0u), u[wi], c0);
            }
#pragma unroll
            for (int wi = 4; wi < 8; ++wi)
            {
                sum = __dp4a(0x01010101, u[wi], sum);
                c1 = __dp4a(static_cast<int>(0xE0E0E0E0u), u[wi], c1);
            }
            stats[idx * 3 + 0] = sum;
            stats[idx * 3 + 1] = c0;
            stats[idx * 3 + 2] = c1;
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
        __global__ void __launch_bounds__(256) moe_gate_up_tc3_kernel(
            const uint8_t *__restrict__ gate_exps, const uint8_t *__restrict__ up_exps,
            const Q81Block *__restrict__ xq, const int32_t *__restrict__ offsets,
            const int32_t *__restrict__ expert_src, Q81Block *__restrict__ acts_q8, int chunks,
            int F, int split_rank)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int MAXM = 64;
            const int e = static_cast<int>(blockIdx.y);
            const int start = offsets[e];
            const int end = offsets[e + 1];
            if (start >= end)
                return;
            const int expert_rows = (split_rank >= 0) ? (F / 2) : F;
            const int blocks_per_rank = expert_rows / 32;
            const int rb = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp & 3;
            const int wt = warp >> 2;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int block_bytes = (QT == 12) ? 144 : 176;
            const int seg_per_row = block_bytes >> 4;
            const size_t row_bytes = static_cast<size_t>(chunks) * block_bytes;
            const size_t expert_bytes = row_bytes * static_cast<size_t>(expert_rows);
            const uint8_t *g_exp = gate_exps + static_cast<size_t>(e) * expert_bytes;
            const uint8_t *u_exp = up_exps + static_cast<size_t>(e) * expert_bytes;
            constexpr int XQ_STRIDE = 272;
            __shared__ __align__(16) uint8_t s_buf[2 * 64 * 176];
            __shared__ __align__(16) int8_t s_xq[64 * XQ_STRIDE];
            __shared__ __align__(16) float s_dx[8 * 64];
            __shared__ __align__(16) float s_sx[8 * 64];
            const int row_local0 = wm * 16 + g;
            const int row_local1 = row_local0 + 8;
            for (int m0 = 0; m0 < end - start; m0 += MAXM)
            {
                const int M = min(MAXM, end - start - m0);
                const int base_slot = start + m0;
                float acc_g[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
                float acc_u[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
                for (int k = 0; k < chunks; ++k)
                {
                    for (int idx = tid; idx < 64 * 8; idx += 256)
                    {
                        const int t_loc = idx >> 3;
                        const int b = idx & 7;
                        const int bs = (b + t_loc) & 7;
                        uint4 *dst = reinterpret_cast<uint4 *>(s_xq + t_loc * XQ_STRIDE + bs * 32);
                        if (t_loc < M)
                        {
                            const int src = expert_src[base_slot + t_loc];
                            const int t = src >> 3;
                            const Q81Block *qb =
                                xq + static_cast<size_t>(t) * (2048 / 32) + k * 8 + b;
                            const uint32_t *w = reinterpret_cast<const uint32_t *>(qb->qs);
                            const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                            const uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
                            dst[0] = make_uint4(w0, w4, w1, w5);
                            dst[1] = make_uint4(w2, w6, w3, w7);
                            const float dx = half_bits_to_float(qb->d);
                            int qsum = __dp4a(0x01010101, static_cast<int>(w0), 0);
                            qsum = __dp4a(0x01010101, static_cast<int>(w1), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w2), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w3), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w4), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w5), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w6), qsum);
                            qsum = __dp4a(0x01010101, static_cast<int>(w7), qsum);
                            s_dx[b * 64 + t_loc] = dx;
                            s_sx[b * 64 + t_loc] = dx * static_cast<float>(qsum);
                        }
                        else
                        {
                            dst[0] = make_uint4(0, 0, 0, 0);
                            dst[1] = make_uint4(0, 0, 0, 0);
                            s_dx[b * 64 + t_loc] = 0.0f;
                            s_sx[b * 64 + t_loc] = 0.0f;
                        }
                    }
                    for (int idx = tid; idx < 64 * seg_per_row; idx += 256)
                    {
                        const int r = idx / seg_per_row;
                        const int seg = idx - r * seg_per_row;
                        const size_t off = static_cast<size_t>(rb * 64 + r) * row_bytes +
                                           static_cast<size_t>(k) * block_bytes + seg * 16u;
                        *reinterpret_cast<uint4 *>(s_buf + r * 176 + seg * 16) =
                            *reinterpret_cast<const uint4 *>(g_exp + off);
                        *reinterpret_cast<uint4 *>(s_buf + (64 + r) * 176 + seg * 16) =
                            *reinterpret_cast<const uint4 *>(u_exp + off);
                    }
                    __syncthreads();
                    if (wt * 32 < M)
                    {
                        const uint8_t *g0 = s_buf + row_local0 * 176;
                        const uint8_t *g1 = s_buf + row_local1 * 176;
                        const uint8_t *u0 = s_buf + (64 + row_local0) * 176;
                        const uint8_t *u1 = s_buf + (64 + row_local1) * 176;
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
#pragma unroll
                            for (int hi = 0; hi < 2; ++hi)
                            {
                                const int b = 2 * j + hi;
                                float gs0, gmn0, gs1, gmn1, us0, umn0, us1, umn1;
                                decode_k4_scale_min(g0 + 4, b, gs0, gmn0);
                                decode_k4_scale_min(g1 + 4, b, gs1, gmn1);
                                decode_k4_scale_min(u0 + 4, b, us0, umn0);
                                decode_k4_scale_min(u1 + 4, b, us1, umn1);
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
                                for (int nt = 0; nt < 4; ++nt)
                                {
                                    const int t_in = wt * 32 + nt * 8 + g;
                                    const int t0 = wt * 32 + nt * 8 + 2 * tig;
                                    const uint2 xv = *reinterpret_cast<const uint2 *>(
                                        s_xq + t_in * XQ_STRIDE + slot * 32 + tig * 8);
                                    const float2 dx =
                                        *reinterpret_cast<const float2 *>(&s_dx[b * 64 + t0]);
                                    const float2 sx =
                                        *reinterpret_cast<const float2 *>(&s_sx[b * 64 + t0]);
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
                if (wt * 32 < M)
                {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        const int t0 = wt * 32 + nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        if (t0 < M)
                        {
                            s_acts[t0 * 64 + row_local0] =
                                (acc_g[nt][0] * sigmoidf_dev(acc_g[nt][0])) * acc_u[nt][0];
                            s_acts[t0 * 64 + row_local1] =
                                (acc_g[nt][2] * sigmoidf_dev(acc_g[nt][2])) * acc_u[nt][2];
                        }
                        if (t1 < M)
                        {
                            s_acts[t1 * 64 + row_local0] =
                                (acc_g[nt][1] * sigmoidf_dev(acc_g[nt][1])) * acc_u[nt][1];
                            s_acts[t1 * 64 + row_local1] =
                                (acc_g[nt][3] * sigmoidf_dev(acc_g[nt][3])) * acc_u[nt][3];
                        }
                    }
                }
                __syncthreads();
                for (int task = warp; task < M * 2; task += 8)
                {
                    const int m = task >> 1;
                    const int hb = task & 1;
                    const int src = expert_src[base_slot + m];
                    write_q8_block_from_warp(s_acts[m * 64 + hb * 32 + lane], lane,
                                             acts_q8 + static_cast<size_t>(src) * blocks_per_rank +
                                                 rb * 2 + hb);
                }
                __syncthreads();
            }
#else
            (void)gate_exps; (void)up_exps; (void)xq; (void)offsets; (void)expert_src;
            (void)acts_q8; (void)chunks; (void)F; (void)split_rank;
#endif
        }

        template <int QT>
        __global__ void __launch_bounds__(256) moe_down_tc_kernel(
            const uint8_t *__restrict__ down_exps, const Q81Block *__restrict__ acts_q8,
            const int32_t *__restrict__ offsets, const int32_t *__restrict__ expert_src,
            const int32_t *__restrict__ act_stats, float *__restrict__ pair_out, int F, int N,
            int split_rank)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int MAXM = 32;
            constexpr int XQ_STRIDE = 272;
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
            const int wr = warp >> 1;
            const int tg = warp & 1;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const uint8_t *eptr = down_exps + static_cast<size_t>(e) * expert_bytes;
            __shared__ __align__(16) uint8_t sw[64][240];
            __shared__ __align__(16) int8_t s_xq[32 * XQ_STRIDE];
            __shared__ __align__(16) float s_dx[8 * 32];
            __shared__ int s_src[32];
            if constexpr (QT == 13)
            {
                constexpr int U4_PER_ROW = 176 / 16;
                for (int idx = tid; idx < 64 * U4_PER_ROW; idx += 256)
                {
                    const int r = idx / U4_PER_ROW;
                    const int seg = idx - r * U4_PER_ROW;
                    *reinterpret_cast<uint4 *>(sw[r] + seg * 16) =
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
                    *reinterpret_cast<uint32_t *>(sw[r] + wi * 4) = load_u32_unaligned2(src);
                }
                if (tid < 64)
                {
                    const uint8_t *src =
                        eptr + static_cast<size_t>(row_base + tid) * 210 + 208;
                    sw[tid][208] = src[0];
                    sw[tid][209] = src[1];
                }
            }
            __syncthreads();
            for (int m0 = 0; m0 < end - start; m0 += MAXM)
            {
                const int M = min(MAXM, end - start - m0);
                const int base_slot = start + m0;
                for (int idx = tid; idx < 32 * 8; idx += 256)
                {
                    const int t_loc = idx >> 3;
                    const int b = idx & 7;
                    const int bs = (b + t_loc) & 7;
                    uint4 *dst = reinterpret_cast<uint4 *>(s_xq + t_loc * XQ_STRIDE + bs * 32);
                    if (t_loc < M)
                    {
                        const int src = expert_src[base_slot + t_loc];
                        if (b == 0)
                            s_src[t_loc] = src;
                        const Q81Block *qb = acts_q8 + static_cast<size_t>(src) * act_blocks + b;
                        const uint32_t *w = reinterpret_cast<const uint32_t *>(qb->qs);
                        const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                        const uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
                        dst[0] = make_uint4(w0, w4, w1, w5);
                        dst[1] = make_uint4(w2, w6, w3, w7);
                        s_dx[b * 32 + t_loc] = half_bits_to_float(qb->d);
                    }
                    else
                    {
                        dst[0] = make_uint4(0, 0, 0, 0);
                        dst[1] = make_uint4(0, 0, 0, 0);
                        s_dx[b * 32 + t_loc] = 0.0f;
                    }
                }
                __syncthreads();
                if (tg * 16 < M)
                {
                    const uint8_t *w0p = sw[wr * 16 + g];
                    const uint8_t *w1p = sw[wr * 16 + g + 8];
                    const uint16_t *h0 = reinterpret_cast<const uint16_t *>(w0p);
                    const uint16_t *h1 = reinterpret_cast<const uint16_t *>(w1p);
                    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    if constexpr (QT == 13)
                    {
                        const float d0_all = half_bits_to_float(h0[0]);
                        const float m0_all = half_bits_to_float(h0[1]);
                        const float d1_all = half_bits_to_float(h1[0]);
                        const float m1_all = half_bits_to_float(h1[1]);
                        const uint32_t qh0_lo =
                            *reinterpret_cast<const uint32_t *>(w0p + 16 + tig * 4);
                        const uint32_t qh0_hi =
                            *reinterpret_cast<const uint32_t *>(w0p + 32 + tig * 4);
                        const uint32_t qh1_lo =
                            *reinterpret_cast<const uint32_t *>(w1p + 16 + tig * 4);
                        const uint32_t qh1_hi =
                            *reinterpret_cast<const uint32_t *>(w1p + 32 + tig * 4);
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
#pragma unroll
                            for (int hi = 0; hi < 2; ++hi)
                            {
                                const int b = 2 * j + hi;
                                float s0, mn0, s1, mn1;
                                decode_k4_scale_min(w0p + 4, b, s0, mn0);
                                decode_k4_scale_min(w1p + 4, b, s1, mn1);
                                uint32_t a0 = (hi == 0) ? (w0l & 0x0F0F0F0Fu)
                                                        : ((w0l >> 4) & 0x0F0F0F0Fu);
                                uint32_t a2 = (hi == 0) ? (w0h & 0x0F0F0F0Fu)
                                                        : ((w0h >> 4) & 0x0F0F0F0Fu);
                                uint32_t a1 = (hi == 0) ? (w1l & 0x0F0F0F0Fu)
                                                        : ((w1l >> 4) & 0x0F0F0F0Fu);
                                uint32_t a3 = (hi == 0) ? (w1h & 0x0F0F0F0Fu)
                                                        : ((w1h >> 4) & 0x0F0F0F0Fu);
                                a0 |= (((qh0_lo >> b) & 0x01010101u) << 4);
                                a2 |= (((qh0_hi >> b) & 0x01010101u) << 4);
                                a1 |= (((qh1_lo >> b) & 0x01010101u) << 4);
                                a3 |= (((qh1_hi >> b) & 0x01010101u) << 4);
                                const int slot = (b + g) & 7;
#pragma unroll
                                for (int nt = 0; nt < 2; ++nt)
                                {
                                    const int tb = tg * 16 + nt * 8;
                                    const int t_in = tb + g;
                                    const int t0 = tb + 2 * tig;
                                    const uint2 xv = *reinterpret_cast<const uint2 *>(
                                        s_xq + t_in * XQ_STRIDE + slot * 32 + tig * 8);
                                    const float2 dx =
                                        *reinterpret_cast<const float2 *>(&s_dx[b * 32 + t0]);
                                    int qsum_g = __dp4a(0x01010101, static_cast<int>(xv.y),
                                                        __dp4a(0x01010101, static_cast<int>(xv.x), 0));
                                    qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 1);
                                    qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 2);
                                    const int qsum0 =
                                        __shfl_sync(0xffffffffu, qsum_g, (2 * tig) << 2);
                                    const int qsum1 =
                                        __shfl_sync(0xffffffffu, qsum_g, ((2 * tig) + 1) << 2);
                                    const float xs0 = dx.x * static_cast<float>(qsum0);
                                    const float xs1 = dx.y * static_cast<float>(qsum1);
                                    int32_t d[4] = {0, 0, 0, 0};
                                    mma_s8_m16n8k32(d, a0, a1, a2, a3, xv.x, xv.y);
                                    acc[nt][0] = fmaf(d0_all * s0 * dx.x, static_cast<float>(d[0]),
                                                      fmaf(-m0_all * mn0, xs0, acc[nt][0]));
                                    acc[nt][1] = fmaf(d0_all * s0 * dx.y, static_cast<float>(d[1]),
                                                      fmaf(-m0_all * mn0, xs1, acc[nt][1]));
                                    acc[nt][2] = fmaf(d1_all * s1 * dx.x, static_cast<float>(d[2]),
                                                      fmaf(-m1_all * mn1, xs0, acc[nt][2]));
                                    acc[nt][3] = fmaf(d1_all * s1 * dx.y, static_cast<float>(d[3]),
                                                      fmaf(-m1_all * mn1, xs1, acc[nt][3]));
                                }
                            }
                        }
                    }
                    else
                    {
                        const float d0_all = half_bits_to_float(h0[104]);
                        const float d1_all = half_bits_to_float(h1[104]);
                        const int8_t *sc0 = reinterpret_cast<const int8_t *>(w0p + 192);
                        const int8_t *sc1 = reinterpret_cast<const int8_t *>(w1p + 192);
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                        {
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
                                    const float dw0 = d0_all * static_cast<float>(sc0[sub]);
                                    const float dw1 = d1_all * static_cast<float>(sc1[sub]);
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
                                    for (int nt = 0; nt < 2; ++nt)
                                    {
                                        const int tb = tg * 16 + nt * 8;
                                        const int t_in = tb + g;
                                        const int t0 = tb + 2 * tig;
                                        const uint2 xv = *reinterpret_cast<const uint2 *>(
                                            s_xq + t_in * XQ_STRIDE + slot * 32 + tig * 8);
                                        const uint32_t bword = (half16 == 0) ? xv.x : xv.y;
                                        const float2 dx =
                                            *reinterpret_cast<const float2 *>(&s_dx[b32 * 32 + t0]);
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
                    }
                    const int row0 = row_base + wr * 16 + g;
                    const int row1 = row0 + 8;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                    {
                        const int t0 = tg * 16 + nt * 8 + 2 * tig;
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
                __syncthreads();
            }
#else
            (void)down_exps; (void)acts_q8; (void)offsets; (void)expert_src; (void)act_stats;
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

    void moe_csr(const int32_t *ids, int32_t *offsets, int32_t *expert_src, int32_t *slot_dest,
                 int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "moe_csr");
        moe_csr_kernel<<<1, 256, 0, stream>>>(ids, offsets, expert_src, slot_dest, T);
        QWEN4_CHECK(cudaGetLastError(), "moe_csr launch", device);
    }

    void moe_expert_gate_up_grouped(int quant, const void *gate_exps, const void *up_exps,
                                    const Q81 *xq, const int32_t *offsets,
                                    const int32_t *expert_src, Q81 *acts_q8, float *gate_tmp,
                                    int device, cudaStream_t stream, int split_rank)
    {
        constexpr int F = kExpertFfn;
        constexpr int chunks = kHidden / 256;
        DeviceGuard guard(device, "moe_expert_gate_up_grouped");
        const int expert_rows = split_rank >= 0 ? F / 2 : F;
        const dim3 grid(expert_rows / 64, kExperts);
        if (quant == 12)
            moe_gate_up_tc3_kernel<12><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, offsets, expert_src, acts_q8, chunks,
                F, split_rank);
        else if (quant == 13)
            moe_gate_up_tc3_kernel<13><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(gate_exps),
                static_cast<const uint8_t *>(up_exps), xq, offsets, expert_src, acts_q8, chunks,
                F, split_rank);
        else
            throw std::invalid_argument("moe_expert_gate_up_grouped: unsupported quant type");
        QWEN4_CHECK(cudaGetLastError(), "moe_expert_gate_up_grouped launch", device);
    }

    void moe_act_stats(const Q81 *acts_q8, int slots, int blocks, int32_t *stats, int device,
                       cudaStream_t stream)
    {
        DeviceGuard guard(device, "moe_act_stats");
        const int total = slots * blocks;
        moe_act_stats_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const Q81Block *>(acts_q8), slots, blocks, stats);
        QWEN4_CHECK(cudaGetLastError(), "moe_act_stats launch", device);
    }

    void moe_expert_down_grouped(int quant, const void *down_exps, const Q81 *acts_q8,
                                 const int32_t *offsets, const int32_t *expert_src,
                                 const int32_t *act_stats, float *pair_out, int device,
                                 cudaStream_t stream, int split_rank)
    {
        constexpr int F = kExpertFfn;
        constexpr int N = kHidden;
        DeviceGuard guard(device, "moe_expert_down_grouped");
        const dim3 grid((N + 63) / 64, kExperts);
        if (quant == 13)
            moe_down_tc_kernel<13><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, offsets, expert_src,
                act_stats, pair_out, F, N, split_rank);
        else if (quant == 14)
            moe_down_tc_kernel<14><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(down_exps), acts_q8, offsets, expert_src,
                act_stats, pair_out, F, N, split_rank);
        else
            throw std::invalid_argument("moe_expert_down_grouped: unsupported quant type");
        QWEN4_CHECK(cudaGetLastError(), "moe_expert_down_grouped launch", device);
    }

    void moe_pair_reduce(const float *pair_out, const int32_t *slot_dest, const float *weights,
                         const float *shared_out, const float *sg_out, float *y, int N, int T,
                         int include_shared, int device, cudaStream_t stream)
    {
        (void)pair_out; (void)slot_dest; (void)weights; (void)shared_out; (void)sg_out; (void)y;
        (void)N; (void)T; (void)include_shared; (void)device; (void)stream;
        throw std::logic_error("moe_pair_reduce: use moe_slot_reduce");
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
