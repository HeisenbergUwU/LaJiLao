// Cascade-3 FP16 GQA tensor-core attention kernels for Turing sm_75.
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __device__ __forceinline__ uint32_t floats_to_half2_bits(float lo, float hi)
        {
            const __half2 h = __floats2half2_rn(lo, hi);
            return *reinterpret_cast<const uint32_t *>(&h);
        }

        // sm_75-legal FP16 tensor-core MMA: D(16x8, f32) = A(16x8, f16) *
        // B(8x8, f16 col-major) + C. Fragment layout (PTX ISA m16n8k8):
        //   lane group g = lane >> 2, t = lane & 3
        //   A reg0 = A[g][2t..2t+1], A reg1 = A[g+8][2t..2t+1]
        //   B reg  = {B[k=2t][n=g], B[k=2t+1][n=g]}
        //   C regs = C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1]
        __device__ __forceinline__ void mma_m16n8k8_f16(float &d0, float &d1, float &d2,
                                                        float &d3, uint32_t a0, uint32_t a1,
                                                        uint32_t b0)
        {
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(b0));
        }

        template <int SUBTILES, bool INT8> __global__ void __launch_bounds__(128, 1)
            gqa_attention_batch_128_gqa16_kernel(const float *__restrict__ q,
                                                 const void *__restrict__ cache_k,
                                                 const void *__restrict__ cache_v,
                                                 const float *__restrict__ scale_k,
                                                 const float *__restrict__ scale_v,
                                                 float *__restrict__ out,
                                                 int pos0,
                                                 int n_head, int n_kv,
                                                 int sw_win, float scale,
                                                 int num_splits,
                                                 float *part_o, float *part_m, float *part_l,
                                                 int cache_cap,
                                                 const int32_t *pos_dev = nullptr)
        {
            constexpr int kHeads = 16;
            constexpr int kWarps = 4;
            constexpr int kBlockKeys = SUBTILES * 8;
            constexpr float kMaskNeg = -1.0e30f;

            const int t = static_cast<int>(blockIdx.x);
            const int kv_h = static_cast<int>(blockIdx.y);
            const int split_id = static_cast<int>(blockIdx.z);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int t4 = lane & 3;

            const int pos = pos_dev ? *pos_dev : (pos0 + t);
            const int end_p = pos + 1;
            const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
            const int base_head = kv_h * kHeads;
            const std::size_t cache_row_stride =
                static_cast<std::size_t>(n_kv) * 128u;
            const __half *ck_head_h =
                static_cast<const __half *>(cache_k) + static_cast<std::size_t>(kv_h) * 128u;
            const __half *cv_head_h =
                static_cast<const __half *>(cache_v) + static_cast<std::size_t>(kv_h) * 128u;
            const int8_t *ck_head_q =
                static_cast<const int8_t *>(cache_k) + static_cast<std::size_t>(kv_h) * 128u;
            const int8_t *cv_head_q =
                static_cast<const int8_t *>(cache_v) + static_cast<std::size_t>(kv_h) * 128u;
            const float *q_base =
                q + (static_cast<std::size_t>(t) * n_head + base_head) * 128u;

            // Load Q into FP16 MMA A-fragments once (16 k-steps x 2 regs).
            uint32_t qfrag[16][2];
#pragma unroll
            for (int ks = 0; ks < 16; ++ks)
            {
                const int d = ks * 8 + 2 * t4;
                const float2 v0 =
                    *reinterpret_cast<const float2 *>(q_base + g * 128 + d);
                const float2 v1 =
                    *reinterpret_cast<const float2 *>(q_base + (g + 8) * 128 + d);
                qfrag[ks][0] = floats_to_half2_bits(v0.x, v0.y);
                qfrag[ks][1] = floats_to_half2_bits(v1.x, v1.y);
            }

            // O accumulators: 16 N-tiles of 8 dims x 4 floats per thread.
            float o[16][4];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
            {
                o[nt][0] = 0.0f;
                o[nt][1] = 0.0f;
                o[nt][2] = 0.0f;
                o[nt][3] = 0.0f;
            }
            float m_a = kMaskNeg, l_a = 0.0f; // head g
            float m_b = kMaskNeg, l_b = 0.0f; // head g + 8

            for (int blk = p0 + (split_id * kWarps + warp) * kBlockKeys; blk < end_p;
                 blk += num_splits * kWarps * kBlockKeys)
            {
                float s[SUBTILES][4];
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    s[st][0] = 0.0f;
                    s[st][1] = 0.0f;
                    s[st][2] = 0.0f;
                    s[st][3] = 0.0f;
                }

                // K row pointers for this lane's key column g per subtile.
                const __half *kbase_h[SUBTILES];
                const int8_t *kbase_q[SUBTILES];
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    const int key_idx = blk + st * 8 + g;
                    const int pkey = (key_idx < end_p) ? key_idx : (end_p - 1);
                    const int slot = (cache_cap > 0) ? (pkey % cache_cap) : pkey;
                    if constexpr (INT8)
                    {
                        kbase_q[st] =
                            ck_head_q + static_cast<std::size_t>(slot) * cache_row_stride;
                    }
                    else
                    {
                        kbase_h[st] =
                            ck_head_h + static_cast<std::size_t>(slot) * cache_row_stride;
                    }
                }

                // QK^T: interleave SUBTILES independent accumulators for ILP.
#pragma unroll
                for (int ks = 0; ks < 16; ++ks)
                {
                    const uint32_t a0 = qfrag[ks][0];
                    const uint32_t a1 = qfrag[ks][1];
                    const int dim = ks * 8 + 2 * t4;
#pragma unroll
                    for (int st = 0; st < SUBTILES; ++st)
                    {
                        uint32_t b;
                        if constexpr (INT8)
                        {
                            const int8_t *kp = kbase_q[st] + dim;
                            const uint16_t raw =
                                __ldg(reinterpret_cast<const uint16_t *>(kp));
                            const int k0 = static_cast<int8_t>(raw & 0xffu);
                            const int k1 = static_cast<int8_t>(raw >> 8);
                            // Raw int8 values are exact in FP16; the per-key FP32
                            // scale is applied to the FP32 score below.
                            const __half2 kh =
                                __halves2half2(__int2half_rn(k0), __int2half_rn(k1));
                            b = *reinterpret_cast<const uint32_t *>(&kh);
                        }
                        else
                        {
                            b = __ldg(reinterpret_cast<const uint32_t *>(kbase_h[st] + dim));
                        }
                        mma_m16n8k8_f16(s[st][0], s[st][1], s[st][2], s[st][3],
                                        a0, a1, b);
                    }
                }

                // Scale and mask keys past the causal end.
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    const int tile_base = blk + st * 8;
                    const int k0 = tile_base + 2 * t4;
                    const bool v0 = (k0 < end_p);
                    const bool v1 = (k0 + 1 < end_p);
                    float sk0 = 1.0f;
                    float sk1 = 1.0f;
                    if constexpr (INT8)
                    {
                        const int pk0 = v0 ? k0 : (end_p - 1);
                        const int pk1 = v1 ? (k0 + 1) : (end_p - 1);
                        const int slot0 = (cache_cap > 0) ? (pk0 % cache_cap) : pk0;
                        const int slot1 = (cache_cap > 0) ? (pk1 % cache_cap) : pk1;
                        sk0 = scale_k[static_cast<std::size_t>(slot0) * n_kv + kv_h];
                        sk1 = scale_k[static_cast<std::size_t>(slot1) * n_kv + kv_h];
                    }
                    s[st][0] = v0 ? s[st][0] * (scale * sk0) : kMaskNeg;
                    s[st][1] = v1 ? s[st][1] * (scale * sk1) : kMaskNeg;
                    s[st][2] = v0 ? s[st][2] * (scale * sk0) : kMaskNeg;
                    s[st][3] = v1 ? s[st][3] * (scale * sk1) : kMaskNeg;
                }

                // Block online softmax for heads g and g+8.
                float lmax_a = kMaskNeg, lmax_b = kMaskNeg;
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    lmax_a = fmaxf(lmax_a, fmaxf(s[st][0], s[st][1]));
                    lmax_b = fmaxf(lmax_b, fmaxf(s[st][2], s[st][3]));
                }
                lmax_a = fmaxf(lmax_a, __shfl_xor_sync(0xffffffffu, lmax_a, 1));
                lmax_a = fmaxf(lmax_a, __shfl_xor_sync(0xffffffffu, lmax_a, 2));
                lmax_b = fmaxf(lmax_b, __shfl_xor_sync(0xffffffffu, lmax_b, 1));
                lmax_b = fmaxf(lmax_b, __shfl_xor_sync(0xffffffffu, lmax_b, 2));
                const float nm_a = fmaxf(m_a, lmax_a);
                const float nm_b = fmaxf(m_b, lmax_b);
                const float corr_a = __expf(m_a - nm_a);
                const float corr_b = __expf(m_b - nm_b);

                uint32_t preg[SUBTILES][2];
                float lsum_a = 0.0f, lsum_b = 0.0f;
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    const float pa0 = __expf(s[st][0] - nm_a);
                    const float pa1 = __expf(s[st][1] - nm_a);
                    const float pb0 = __expf(s[st][2] - nm_b);
                    const float pb1 = __expf(s[st][3] - nm_b);
                    lsum_a += pa0 + pa1;
                    lsum_b += pb0 + pb1;
                    float sv0 = 1.0f, sv1 = 1.0f;
                    if constexpr (INT8)
                    {
                        const int tile_base = blk + st * 8;
                        const int key0 = tile_base + 2 * t4;
                        const int key1 = key0 + 1;
                        const int pk0 = (key0 < end_p) ? key0 : (end_p - 1);
                        const int pk1 = (key1 < end_p) ? key1 : (end_p - 1);
                        const int slot0 = (cache_cap > 0) ? (pk0 % cache_cap) : pk0;
                        const int slot1 = (cache_cap > 0) ? (pk1 % cache_cap) : pk1;
                        sv0 = scale_v[static_cast<std::size_t>(slot0) * n_kv + kv_h];
                        sv1 = scale_v[static_cast<std::size_t>(slot1) * n_kv + kv_h];
                    }
                    preg[st][0] = floats_to_half2_bits(pa0 * sv0, pa1 * sv1);
                    preg[st][1] = floats_to_half2_bits(pb0 * sv0, pb1 * sv1);
                }
                lsum_a += __shfl_xor_sync(0xffffffffu, lsum_a, 1);
                lsum_a += __shfl_xor_sync(0xffffffffu, lsum_a, 2);
                lsum_b += __shfl_xor_sync(0xffffffffu, lsum_b, 1);
                lsum_b += __shfl_xor_sync(0xffffffffu, lsum_b, 2);
                l_a = l_a * corr_a + lsum_a;
                m_a = nm_a;
                l_b = l_b * corr_b + lsum_b;
                m_b = nm_b;

                // One rescale of O per key block.
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
                {
                    o[nt][0] *= corr_a;
                    o[nt][1] *= corr_a;
                    o[nt][2] *= corr_b;
                    o[nt][3] *= corr_b;
                }

                // PV: P(16 heads x 8 keys) * V(8 keys x 128 dims).
#pragma unroll
                for (int st = 0; st < SUBTILES; ++st)
                {
                    const int tile_base = blk + st * 8;
                    const int ky0 = tile_base + 2 * t4;
                    const int ky1 = ky0 + 1;
                    const int pk0 = (ky0 < end_p) ? ky0 : (end_p - 1);
                    const int pk1 = (ky1 < end_p) ? ky1 : (end_p - 1);
                    const int slot0 = (cache_cap > 0) ? (pk0 % cache_cap) : pk0;
                    const int slot1 = (cache_cap > 0) ? (pk1 % cache_cap) : pk1;
                    const __half *vrow0_h =
                        cv_head_h + static_cast<std::size_t>(slot0) * cache_row_stride;
                    const __half *vrow1_h =
                        cv_head_h + static_cast<std::size_t>(slot1) * cache_row_stride;
                    const int8_t *vrow0_q =
                        cv_head_q + static_cast<std::size_t>(slot0) * cache_row_stride;
                    const int8_t *vrow1_q =
                        cv_head_q + static_cast<std::size_t>(slot1) * cache_row_stride;
                    const uint32_t a0 = preg[st][0];
                    const uint32_t a1 = preg[st][1];
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt)
                    {
                        const int dim = nt * 8 + g;
                        uint32_t b0;
                        if constexpr (INT8)
                        {
                            const int v0 = static_cast<int>(__ldg(vrow0_q + dim));
                            const int v1 = static_cast<int>(__ldg(vrow1_q + dim));
                            const __half2 vh =
                                __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                            b0 = *reinterpret_cast<const uint32_t *>(&vh);
                        }
                        else
                        {
                            const uint32_t lo = static_cast<uint32_t>(__ldg(
                                reinterpret_cast<const unsigned short *>(vrow0_h + dim)));
                            const uint32_t hi = static_cast<uint32_t>(__ldg(
                                reinterpret_cast<const unsigned short *>(vrow1_h + dim)));
                            b0 = lo | (hi << 16);
                        }
                        mma_m16n8k8_f16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                        a0, a1, b0);
                    }
                }
            }

            // Combine warp partials in two 64-dim passes to keep static shared
            // memory ~17KB, allowing 2 CTAs per SM when registers permit.
            __shared__ float sh_o[kWarps][kHeads][64];
            __shared__ float sh_m[kWarps][kHeads];
            __shared__ float sh_l[kWarps][kHeads];

            if (t4 == 0)
            {
                sh_m[warp][g] = m_a;
                sh_l[warp][g] = l_a;
                sh_m[warp][g + 8] = m_b;
                sh_l[warp][g + 8] = l_b;
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                const int d = nt * 8 + 2 * t4;
                sh_o[warp][g][d] = o[nt][0];
                sh_o[warp][g][d + 1] = o[nt][1];
                sh_o[warp][g + 8][d] = o[nt][2];
                sh_o[warp][g + 8][d + 1] = o[nt][3];
            }
            __syncthreads();

            const int head_local = tid >> 3; // 0..15 (8 threads per head)
            const int sub = tid & 7;
            float mx = sh_m[0][head_local];
#pragma unroll
            for (int w = 1; w < kWarps; ++w)
                mx = fmaxf(mx, sh_m[w][head_local]);
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            float denom = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
            {
                const float e = (sh_l[w][head_local] > 0.0f)
                                    ? __expf(sh_m[w][head_local] - mx)
                                    : 0.0f;
                if (w == 0)
                    w0 = e;
                else if (w == 1)
                    w1 = e;
                else if (w == 2)
                    w2 = e;
                else
                    w3 = e;
                denom += sh_l[w][head_local] * e;
            }
            const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const std::size_t part_head =
                ((static_cast<std::size_t>(split_id) * static_cast<std::size_t>(gridDim.x) +
                  static_cast<std::size_t>(t)) *
                     static_cast<std::size_t>(n_kv) +
                 static_cast<std::size_t>(kv_h)) *
                    16u +
                static_cast<std::size_t>(head_local);
            if (num_splits > 1 && sub == 0)
            {
                part_m[part_head] = mx;
                part_l[part_head] = denom;
            }
            const float out_scale = (num_splits > 1) ? 1.0f : inv_denom;
            const std::size_t out_row =
                (static_cast<std::size_t>(t) * n_head + base_head + head_local) * 128u;
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const int d = sub * 8 + k;
                const float val = sh_o[0][head_local][d] * w0 +
                                  sh_o[1][head_local][d] * w1 +
                                  sh_o[2][head_local][d] * w2 +
                                  sh_o[3][head_local][d] * w3;
                if (num_splits > 1)
                    part_o[part_head * 128u + static_cast<std::size_t>(d)] = val;
                else
                    out[out_row + d] = val * out_scale;
            }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                const int d = nt * 8 + 2 * t4;
                sh_o[warp][g][d] = o[8 + nt][0];
                sh_o[warp][g][d + 1] = o[8 + nt][1];
                sh_o[warp][g + 8][d] = o[8 + nt][2];
                sh_o[warp][g + 8][d + 1] = o[8 + nt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const int d = sub * 8 + k;
                const float val = sh_o[0][head_local][d] * w0 +
                                  sh_o[1][head_local][d] * w1 +
                                  sh_o[2][head_local][d] * w2 +
                                  sh_o[3][head_local][d] * w3;
                if (num_splits > 1)
                    part_o[part_head * 128u + 64u + static_cast<std::size_t>(d)] = val;
                else
                    out[out_row + 64 + d] = val * out_scale;
            }
        }

        struct alignas(4) OutQ81Block
        {
            uint16_t d;
            uint16_t s;
            int8_t qs[32];
        };

        __global__ void __launch_bounds__(128) gqa_decode_mma_tp_combine_q8_kernel(
            const float *__restrict__ part_o, const float *__restrict__ part_m,
            const float *__restrict__ part_l, void *__restrict__ out_q8, int splits)
        {
            const int head = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            __shared__ float sm[256];
            __shared__ float sl[256];
            __shared__ float sw[256];
            if (d < splits)
            {
                const int idx = d * 16 + head;
                sm[d] = part_m[idx];
                sl[d] = part_l[idx];
            }
            __syncthreads();
            float mmax = -INFINITY;
            for (int s = 0; s < splits; ++s)
                mmax = fmaxf(mmax, sm[s]);
            if (d < splits)
                sw[d] = sl[d] > 0.0f ? __expf(sm[d] - mmax) : 0.0f;
            __syncthreads();
            float lsum = 0.0f;
            for (int s = 0; s < splits; ++s)
                lsum += sl[s] * sw[s];
            const float inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
            float acc = 0.0f;
            for (int s = 0; s < splits; ++s)
            {
                const float wv = sw[s];
                if (wv > 0.0f)
                    acc = fmaf(part_o[(static_cast<size_t>(s) * 16 + head) * 128u + d],
                               wv, acc);
            }
            const float val = acc * inv;
            const int lane = d & 31;
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float scale = amax / 127.0f;
            const float inv_scale =
                (amax > 0.0f && scale != 0.0f) ? (1.0f / scale) : 0.0f;
            int q = 0;
            if (amax > 0.0f)
            {
                float qf = rintf(val * inv_scale);
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                q = static_cast<int>(qf);
            }
            float sum = static_cast<float>(q);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            OutQ81Block *dst =
                reinterpret_cast<OutQ81Block *>(out_q8) + head * 4 + (d >> 5);
            dst->qs[lane] = static_cast<int8_t>(q);
            if (lane == 0)
            {
                const uint16_t db = __half_as_ushort(__float2half_rn(scale));
                const float sval = fminf(fmaxf(scale * sum, -65504.0f), 65504.0f);
                dst->d = db;
                dst->s = __half_as_ushort(__float2half_rn(sval));
            }
        }
    } // namespace

    void gqa_attention_batch_on_device(const float *q, const void *cache_k,
                                       const void *cache_v, float *out, int pos0, int T,
                                       int n_head, int n_kv, int head_dim, int sliding_window,
                                       float scale, int device, cudaStream_t stream,
                                       float *split_workspace, int cache_cap)
    {
        (void)split_workspace;
        if (T <= 0)
            return;
        if (head_dim != 128 || n_head != 16 * n_kv)
            throw std::invalid_argument("gqa_attention_batch_on_device: unsupported shape");
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess || (cur != device && cudaSetDevice(device) != cudaSuccess))
            throw std::runtime_error("gqa_attention_batch_on_device: device setup failed");
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_kv));
        gqa_attention_batch_128_gqa16_kernel<4, false><<<grid, 128, 0, stream>>>(
            q, cache_k, cache_v, nullptr, nullptr, out, pos0, n_head, n_kv, sliding_window,
            scale, 1, nullptr, nullptr, nullptr, cache_cap);
        const cudaError_t err = cudaGetLastError();
        if (cur != device)
            (void)cudaSetDevice(cur);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("gqa_attention_batch_on_device: ") +
                                     cudaGetErrorString(err));
    }

    void gqa_attention_decode_mma_tp_q8(const float *q, const void *cache_k,
                                        const void *cache_v, const int32_t *pos_dev, int pos,
                                        void *out_q8, int splits, float scale, float *workspace,
                                        int device, cudaStream_t stream)
    {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess || (cur != device && cudaSetDevice(device) != cudaSuccess))
            throw std::runtime_error("gqa_attention_decode_mma_tp_q8: device setup failed");
        const std::size_t part_heads = static_cast<std::size_t>(splits) * 16u;
        float *part_o = workspace;
        float *part_m = part_o + part_heads * 128u;
        float *part_l = part_m + part_heads;
        const dim3 grid(1u, 1u, static_cast<unsigned>(splits));
        gqa_attention_batch_128_gqa16_kernel<4, false><<<grid, 128, 0, stream>>>(
            q, cache_k, cache_v, nullptr, nullptr, nullptr, pos, 16, 1, 0, scale, splits,
            part_o, part_m, part_l, 0, pos_dev);
        cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess)
        {
            gqa_decode_mma_tp_combine_q8_kernel<<<16, 128, 0, stream>>>(
                part_o, part_m, part_l, out_q8, splits);
            err = cudaGetLastError();
        }
        if (cur != device)
            (void)cudaSetDevice(cur);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("gqa_attention_decode_mma_tp_q8: ") +
                                     cudaGetErrorString(err));
    }
} // namespace lajilao::models::cascade3::kernels
