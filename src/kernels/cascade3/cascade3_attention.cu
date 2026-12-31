// Cascade-3 NoPE causal GQA attention kernels.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __global__ void __launch_bounds__(256) attn_write_kv_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            float *__restrict__ k_cache, float *__restrict__ v_cache, int pos)
        {
            const int i = static_cast<int>(threadIdx.x);
            if (i < kKvDim)
            {
                const size_t off = static_cast<size_t>(pos) * kKvDim + i;
                k_cache[off] = kraw[i];
                v_cache[off] = vraw[i];
            }
        }

        // One block per query head, 8 warps split the key range (strided by 8)
        // for occupancy on long contexts, then combine online-softmax partials.
        __global__ void __launch_bounds__(256) attn_attend_nope_kernel(
            const float *__restrict__ q, const float *__restrict__ k_cache,
            const float *__restrict__ v_cache, int pos, float *__restrict__ out)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int head = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int kv_head = head / (kAttnHeads / kAttnKvHeads);
            const float scale = 0.08838834764831845f; // 1/sqrt(128)
            float qv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                qv[j] = q[head * kAttnHeadDim + lane + 32 * j] * scale;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m = -INFINITY;
            float l = 0.0f;
            for (int t = warp; t <= pos; t += 8)
            {
                const float *kt = k_cache + static_cast<size_t>(t) * kKvDim +
                                  kv_head * kAttnHeadDim;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot = fmaf(qv[j], kt[lane + 32 * j], dot);
                dot = warp_sum_all(dot);
                const float m_new = fmaxf(m, dot);
                const float alpha = expf(m - m_new);
                const float p = expf(dot - m_new);
                l = l * alpha + p;
                const float *vt = v_cache + static_cast<size_t>(t) * kKvDim +
                                  kv_head * kAttnHeadDim;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[j] = fmaf(p, vt[lane + 32 * j], acc[j] * alpha);
                m = m_new;
            }
            __shared__ float sm[8];
            __shared__ float sl[8];
            __shared__ float sacc[8][kAttnHeadDim];
            if (lane == 0)
            {
                sm[warp] = m;
                sl[warp] = l;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sacc[warp][lane + 32 * j] = acc[j];
            __syncthreads();
            if (warp == 0)
            {
                float mmax = sm[0];
#pragma unroll
                for (int w = 1; w < 8; ++w)
                    mmax = fmaxf(mmax, sm[w]);
                float lsum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                {
                    if (sl[w] > 0.0f)
                        lsum += sl[w] * expf(sm[w] - mmax);
                }
                const float inv_l = lsum > 0.0f ? 1.0f / lsum : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int d = lane + 32 * j;
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                    {
                        if (sl[w] > 0.0f)
                            v += sacc[w][d] * expf(sm[w] - mmax);
                    }
                    out[head * kAttnHeadDim + d] = v * inv_l;
                }
            }
#else
            (void)q; (void)k_cache; (void)v_cache; (void)pos; (void)out;
#endif
        }

        constexpr int kAttnTileKeys = 16;

        template <typename CacheT>
        __device__ __forceinline__ float cache_load(CacheT v)
        {
            return static_cast<float>(v);
        }
        template <>
        __device__ __forceinline__ float cache_load<uint16_t>(uint16_t v)
        {
            return __half2float(__ushort_as_half(v));
        }

        template <typename CacheT>
        __global__ void __launch_bounds__(512) attn_attend_split_kernel(
            const float *__restrict__ q, const CacheT *__restrict__ k_cache,
            const CacheT *__restrict__ v_cache, const int32_t *__restrict__ pos_dev, int pos,
            float *__restrict__ partial)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            if (pos_dev)
                pos = *pos_dev;
            const int split = static_cast<int>(blockIdx.x);
            const int kv_head = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int head = kv_head * 16 + warp;
            const float scale = 0.08838834764831845f;
            float qv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                qv[j] = q[head * kAttnHeadDim + lane + 32 * j] * scale;
            __shared__ float sh_k[kAttnTileKeys][kAttnHeadDim];
            __shared__ float sh_v[kAttnTileKeys][kAttnHeadDim];
            const int total_keys = pos + 1;
            const int chunk =
                (total_keys + kAttnDecodeSplits - 1) / kAttnDecodeSplits;
            const int k0 = split * chunk;
            const int k1 = min(total_keys, k0 + chunk);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m = -INFINITY;
            float l = 0.0f;
            for (int start = k0; start < k1; start += kAttnTileKeys)
            {
                const int tile_n = min(kAttnTileKeys, k1 - start);
                for (int idx = tid; idx < kAttnTileKeys * 256; idx += 512)
                {
                    const int tt = idx >> 8;
                    const int rem = idx & 255;
                    const int dv = rem & 127;
                    if (tt < tile_n)
                    {
                        const size_t cache_off =
                            static_cast<size_t>(start + tt) * kKvDim +
                            kv_head * kAttnHeadDim + dv;
                        if (rem < 128)
                            sh_k[tt][dv] = cache_load(k_cache[cache_off]);
                        else
                            sh_v[tt][dv] = cache_load(v_cache[cache_off]);
                    }
                }
                __syncthreads();
                for (int tt = 0; tt < tile_n; ++tt)
                {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dot = fmaf(qv[j], sh_k[tt][lane + 32 * j], dot);
                    dot = warp_sum_all(dot);
                    const float m_new = fmaxf(m, dot);
                    const float alpha = expf(m - m_new);
                    const float p = expf(dot - m_new);
                    l = l * alpha + p;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[j] = fmaf(p, sh_v[tt][lane + 32 * j], acc[j] * alpha);
                    m = m_new;
                }
                __syncthreads();
            }
            const size_t base =
                (static_cast<size_t>(split) * kAttnHeads + head) * kAttnPartialStride;
            if (lane == 0)
            {
                partial[base + 0] = m;
                partial[base + 1] = l;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                partial[base + 2 + lane + 32 * j] = acc[j];
#else
            (void)q; (void)k_cache; (void)v_cache; (void)pos_dev; (void)pos; (void)partial;
#endif
        }

        __global__ void __launch_bounds__(256) attn_write_kv_half_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache,
            const int32_t *__restrict__ pos_dev, int pos)
        {
            if (pos_dev)
                pos = *pos_dev;
            const int i = static_cast<int>(threadIdx.x);
            if (i < kKvDim)
            {
                const size_t off = static_cast<size_t>(pos) * kKvDim + i;
                k_cache[off] = __half_as_ushort(__float2half_rn(kraw[i]));
                v_cache[off] = __half_as_ushort(__float2half_rn(vraw[i]));
            }
        }

        __global__ void __launch_bounds__(256) attn_write_kv_batch_half_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache, int pos0, int T)
        {
            const int64_t total = static_cast<int64_t>(T) * kKvDim;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (idx >= total)
                return;
            const int64_t t = idx / kKvDim;
            const int i = static_cast<int>(idx % kKvDim);
            const size_t dst = static_cast<size_t>(pos0 + t) * kKvDim + i;
            k_cache[dst] = __half_as_ushort(__float2half_rn(kraw[idx]));
            v_cache[dst] = __half_as_ushort(__float2half_rn(vraw[idx]));
        }

        __global__ void __launch_bounds__(256) convert_f32_to_f16_kernel(
            const float *__restrict__ src, uint16_t *__restrict__ dst, int64_t n)
        {
            const int64_t i =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (i < n)
                dst[i] = __half_as_ushort(__float2half_rn(src[i]));
        }

        __global__ void __launch_bounds__(128) attn_combine_split_kernel(
            const float *__restrict__ partial, float *__restrict__ out)
        {
            const int head = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            float mmax = -INFINITY;
            for (int s = 0; s < kAttnDecodeSplits; ++s)
            {
                const float m =
                    partial[(static_cast<size_t>(s) * kAttnHeads + head) *
                                kAttnPartialStride +
                            0];
                mmax = fmaxf(mmax, m);
            }
            float lsum = 0.0f;
            for (int s = 0; s < kAttnDecodeSplits; ++s)
            {
                const size_t base = (static_cast<size_t>(s) * kAttnHeads + head) *
                                    kAttnPartialStride;
                const float m = partial[base + 0];
                const float l = partial[base + 1];
                if (l > 0.0f)
                    lsum += l * expf(m - mmax);
            }
            const float inv_l = lsum > 0.0f ? 1.0f / lsum : 0.0f;
            float acc = 0.0f;
            for (int s = 0; s < kAttnDecodeSplits; ++s)
            {
                const size_t base = (static_cast<size_t>(s) * kAttnHeads + head) *
                                    kAttnPartialStride;
                const float m = partial[base + 0];
                const float l = partial[base + 1];
                if (l > 0.0f)
                    acc = fmaf(partial[base + 2 + d], expf(m - mmax), acc);
            }
            out[head * kAttnHeadDim + d] = acc * inv_l;
        }
    } // namespace

    void attn_write_kv(const float *kraw, const float *vraw, float *k_cache,
                       float *v_cache, int pos, int device, cudaStream_t stream)
    {
        if (pos < 0)
            throw std::invalid_argument("attn_write_kv: invalid pos");
        set_device(device);
        attn_write_kv_kernel<<<1, 256, 0, stream>>>(kraw, vraw, k_cache, v_cache, pos);
        check_launch(cudaGetLastError(), "attn_write_kv", device);
    }

    void attn_attend_nope(const float *q, const float *k_cache, const float *v_cache,
                          int pos, float *out, int device, cudaStream_t stream)
    {
        if (pos < 0)
            throw std::invalid_argument("attn_attend_nope: invalid pos");
        set_device(device);
        attn_attend_nope_kernel<<<kAttnHeads, 256, 0, stream>>>(q, k_cache, v_cache, pos, out);
        check_launch(cudaGetLastError(), "attn_attend_nope", device);
    }

    void attn_attend_nope_split(const float *q, const float *k_cache, const float *v_cache,
                                const int32_t *pos_dev, int pos, float *partial, float *out,
                                int device, cudaStream_t stream)
    {
        set_device(device);
        attn_attend_split_kernel<float>
            <<<dim3(kAttnDecodeSplits, kAttnKvHeads), 512, 0, stream>>>(
                q, k_cache, v_cache, pos_dev, pos, partial);
        check_launch(cudaGetLastError(), "attn_attend_nope_split", device);
        attn_combine_split_kernel<<<kAttnHeads, 128, 0, stream>>>(partial, out);
        check_launch(cudaGetLastError(), "attn_combine_split", device);
    }

    void attn_write_kv_half(const float *kraw, const float *vraw, void *k_cache,
                            void *v_cache, const int32_t *pos_dev, int pos, int device,
                            cudaStream_t stream)
    {
        set_device(device);
        attn_write_kv_half_kernel<<<1, 256, 0, stream>>>(
            kraw, vraw, static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache),
            pos_dev, pos);
        check_launch(cudaGetLastError(), "attn_write_kv_half", device);
    }

    void attn_write_kv_batch_half(const float *kraw, const float *vraw, void *k_cache,
                                  void *v_cache, int pos0, int T, int device,
                                  cudaStream_t stream)
    {
        const int64_t total = static_cast<int64_t>(T) * kKvDim;
        set_device(device);
        attn_write_kv_batch_half_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                          stream>>>(
            kraw, vraw, static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache),
            pos0, T);
        check_launch(cudaGetLastError(), "attn_write_kv_batch_half", device);
    }

    void attn_attend_nope_split_half(const float *q, const void *k_cache,
                                     const void *v_cache, const int32_t *pos_dev, int pos,
                                     float *partial, float *out, int device,
                                     cudaStream_t stream)
    {
        set_device(device);
        attn_attend_split_kernel<uint16_t>
            <<<dim3(kAttnDecodeSplits, kAttnKvHeads), 512, 0, stream>>>(
                q, static_cast<const uint16_t *>(k_cache),
                static_cast<const uint16_t *>(v_cache), pos_dev, pos, partial);
        check_launch(cudaGetLastError(), "attn_attend_nope_split_half", device);
        attn_combine_split_kernel<<<kAttnHeads, 128, 0, stream>>>(partial, out);
        check_launch(cudaGetLastError(), "attn_combine_split_half", device);
    }

    void convert_f32_to_f16(const float *src, uint16_t *dst, int64_t n, int device,
                            cudaStream_t stream)
    {
        set_device(device);
        convert_f32_to_f16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            src, dst, n);
        check_launch(cudaGetLastError(), "convert_f32_to_f16", device);
    }
} // namespace lajilao::models::cascade3::kernels
