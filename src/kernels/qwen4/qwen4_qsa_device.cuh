// Shared __device__ helpers; kept separate from __global__ kernel files.
#pragma once

#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
        __device__ __forceinline__ float rope_inv_freq(int i)
        {
            // theta^(-2*i/64), pair i=0..31
            return powf(1.0e7f, -2.0f * static_cast<float>(i) / 64.0f);
        }

        // Cache layout stores each lane's 8 strided dims (j*32+lane) contiguously:
        // cache[cell][lane*8 + j]. This lets attention read one uint4 per cell per lane.
        __device__ __forceinline__ float half_word(const uint4 &v, int j)
        {
            const uint32_t w = (j < 2) ? v.x : ((j < 4) ? v.y : ((j < 6) ? v.z : v.w));
            const uint32_t bits = (j & 1) ? (w >> 16) : (w & 0xffffu);
            return half_bits_to_float(static_cast<uint16_t>(bits));
        }


        __device__ __forceinline__ float indexer_inv_freq(int pair)
        {
            return powf(1.0e7f, -2.0f * static_cast<float>(pair) / 64.0f);
        }

        __device__ __forceinline__ void mma_f16_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1,
                                                        uint32_t b0)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(b0));
#else
            (void)d; (void)a0; (void)a1; (void)b0;
#endif
        }

        __device__ __forceinline__ uint32_t float_order_key(float f)
        {
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }

        // QSA indexer score: GELU-ish sum of four 128-d head dot products for
        // one pooled/dead key block, shared by batch and decode kernels.
        __device__ __forceinline__ float qsa_indexer_key_score(const float *key,
                                                               const float4 (&q4)[4], int lane)
        {
            const float4 k4 = *reinterpret_cast<const float4 *>(key + lane * 4);
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                float d = k4.x * q4[h].x + k4.y * q4[h].y + k4.z * q4[h].z + k4.w * q4[h].w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    d += __shfl_xor_sync(0xffffffffu, d, off);
                score += d > 0.0f ? d : 0.0f;
            }
            return score;
        }

        // Merge NW warp-level softmax partials (shared arrays indexed by warp)
        // into one lane-wise 8-value accumulator plus global max/denominator.
        template <int NW>
        __device__ __forceinline__ void qsa_merge_warp_partials(
            const float (&s_acc)[NW][8][32], const float (&s_m)[NW], const float (&s_l)[NW],
            int lane, float &GM, float &GL, float (&gacc)[8])
        {
            GM = -INFINITY;
#pragma unroll
            for (int w = 0; w < NW; ++w)
                if (s_l[w] > 0.0f && s_m[w] > GM)
                    GM = s_m[w];
            GL = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                gacc[j] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w)
            {
                if (s_l[w] <= 0.0f)
                    continue;
                const float ww = __expf(s_m[w] - GM);
                GL += ww * s_l[w];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gacc[j] += ww * s_acc[w][j][lane];
            }
        }

        // One QSA cache cell update for the 8 strided dims owned by a lane.
        __device__ __forceinline__ void qsa_attn8_step(const float (&qv)[8],
                                                       const uint16_t *__restrict__ ck,
                                                       const uint16_t *__restrict__ cv,
                                                       size_t off, float &m, float &l,
                                                       float (&acc)[8])
        {
            const uint4 kv = *reinterpret_cast<const uint4 *>(ck + off);
            const uint4 vv = *reinterpret_cast<const uint4 *>(cv + off);
            float prod = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                prod = fmaf(qv[j], half_word(kv, j), prod);
#pragma unroll
            for (int r = 16; r > 0; r >>= 1)
                prod += __shfl_xor_sync(0xffffffffu, prod, r);
            prod *= 0.0625f; // 1/sqrt(256)
            const float m_new = fmaxf(m, prod);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            const float p = __expf(prod - m_new);
            l = l * alpha + p;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = fmaf(acc[j], alpha, p * half_word(vv, j));
            m = m_new;
        }

        // Accumulate a strided range of QSA partial-attention buffers into one
        // warp's online-softmax state (8 values per lane).
        __device__ __forceinline__ void qsa_merge_partial_range(const float *part, int h, int begin,
                                                                int end, int step, int lane,
                                                                float &M, float &L, float (&acc)[8])
        {
            for (int z = begin; z < end; z += step)
            {
                const float *pb = part + static_cast<size_t>(z * 8 + h) * 258u;
                if (pb[1] <= 0.0f)
                    continue;
                const float mz = pb[0];
                if (mz > M)
                {
                    const float sc = (M == -INFINITY) ? 0.0f : __expf(M - mz);
                    L *= sc;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[j] *= sc;
                    M = mz;
                }
                const float w = __expf(mz - M);
                L += w * pb[1];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] += w * pb[2 + j * 32 + lane];
            }
        }

        // 256-thread QSA head norm + interleaved RoPE prep shared by q/k kernels.
        __device__ __forceinline__ void qsa_norm_rope_256(const float *__restrict__ x,
                                                          const float *__restrict__ norm, int pos,
                                                          float *buf, float *red, int tid,
                                                          int lane, int warp)
        {
            __shared__ float inv;
            const float v = x[tid];
            float ss = warp_sum(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                inv = rsqrtf(t / 256.0f + 1e-6f);
            }
            __syncthreads();
            buf[tid] = v * inv * norm[tid];
            __syncthreads();
            if (tid < 32)
            {
                const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = buf[tid], b = buf[tid + 32];
                buf[tid] = a * cs - b * sn;
                buf[tid + 32] = a * sn + b * cs;
            }
            __syncthreads();
        }
} // namespace lajilao::models::qwen4::kernels
