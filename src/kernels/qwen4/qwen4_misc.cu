// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_misc_device.cuh"

#include <cooperative_groups.h>

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        __global__ void allreduce_sum2_kernel(float *__restrict__ out,
                                              const float *__restrict__ local,
                                              const float *__restrict__ peer, int n)
        {
            const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (i < n)
                out[i] = local[i] + peer[i];
        }

        // ---------------- argmax ----------------
        template <bool WithVal>
        __global__ void __launch_bounds__(1024) argmax_f32_kernel(
            const float *__restrict__ x, int n, int32_t *__restrict__ out_idx,
            float *__restrict__ out_val)
        {
            __shared__ float sv[1024];
            __shared__ int si[1024];
            const int tid = static_cast<int>(threadIdx.x);
            float best = -INFINITY;
            int besti = 0x7fffffff;
            const int n4 = n & ~3;
            const int tid4 = tid * 4;
            for (int i = tid4; i < n4; i += 4096)
            {
                const float4 v4 = *reinterpret_cast<const float4 *>(x + i);
                const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int idx = i + j;
                    if (vv[j] > best || (vv[j] == best && idx < besti))
                    {
                        best = vv[j];
                        besti = idx;
                    }
                }
            }
            for (int i = n4 + tid; i < n; i += 1024)
            {
                const float v = x[i];
                if (v > best || (v == best && i < besti))
                {
                    best = v;
                    besti = i;
                }
            }
            sv[tid] = best;
            si[tid] = besti;
            __syncthreads();
            for (int stride = 512; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                {
                    const float a = sv[tid], b = sv[tid + stride];
                    const int ia = si[tid], ib = si[tid + stride];
                    if (b > a || (b == a && ib < ia))
                    {
                        sv[tid] = b;
                        si[tid] = ib;
                    }
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                out_idx[0] = si[0];
                if constexpr (WithVal)
                    out_val[0] = sv[0];
            }
        }

        __global__ void init_h_from_emb_batch_kernel(const float *__restrict__ emb,
                                                     float *__restrict__ h, int T, int dim)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const float *e = emb + static_cast<size_t>(t) * dim;
            float *base = h + static_cast<size_t>(t) * 4u * dim;
            for (int i = tid * 4; i < dim; i += 256 * 4)
            {
                const float4 v = *reinterpret_cast<const float4 *>(e + i);
                *reinterpret_cast<float4 *>(base + i) = v;
                *reinterpret_cast<float4 *>(base + dim + i) = v;
                *reinterpret_cast<float4 *>(base + 2 * dim + i) = v;
                *reinterpret_cast<float4 *>(base + 3 * dim + i) = v;
            }
        }

        // Device-wide radix select for top-k logits candidates. Per-pass
        // histograms live in separate device buffers zeroed before pass 0 so
        // only one grid sync is needed per radix pass.
        __device__ int g_topk_hist[4][256];

        __global__ void __launch_bounds__(256) topk_logits_select_kernel(
            const float *__restrict__ x, int n, int k, float *__restrict__ out_vals,
            int32_t *__restrict__ out_idx, int32_t *__restrict__ out_count, int max_out)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            namespace cg = cooperative_groups;
            cg::grid_group grid = cg::this_grid();
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int bid = static_cast<int>(blockIdx.x);
            const int nblocks = static_cast<int>(gridDim.x);
            if (bid == 0)
            {
                if (tid == 0)
                    *out_count = 0;
                for (int i = tid; i < 4 * 256; i += 256)
                    g_topk_hist[i >> 8][i & 255] = 0;
            }
            grid.sync();
            __shared__ int hist[256];
            __shared__ int s_warp[8];
            __shared__ int s_digit, s_above;
            uint32_t prefix = 0;
            int above = 0;
            const int stride = nblocks * 256;
            for (int pass = 0; pass < 4; ++pass)
            {
                const int shift = 24 - 8 * pass;
                const uint32_t hi_mask =
                    (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
                hist[tid] = 0;
                __syncthreads();
                for (int i = bid * 256 + tid; i < n; i += stride)
                {
                    const uint32_t key = sample_float_order_key(x[i]);
                    if ((key & hi_mask) == (prefix & hi_mask))
                        atomicAdd(&hist[(key >> shift) & 255u], 1);
                }
                __syncthreads();
                if (hist[tid] != 0)
                    atomicAdd(&g_topk_hist[pass][tid], hist[tid]);
                grid.sync();
                const int bin = 255 - tid;
                const int hist_bin = g_topk_hist[pass][bin];
                int hv = hist_bin;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1)
                {
                    const int w = __shfl_up_sync(0xffffffffu, hv, off);
                    if (lane >= off)
                        hv += w;
                }
                if (lane == 31)
                    s_warp[warp] = hv;
                __syncthreads();
                if (warp == 0)
                {
                    int wv = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
                    for (int off = 1; off < 8; off <<= 1)
                    {
                        const int w = __shfl_up_sync(0xffffffffu, wv, off);
                        if (lane >= off)
                            wv += w;
                    }
                    if (lane < 8)
                        s_warp[lane] = wv;
                }
                __syncthreads();
                const int suffix_incl = hv + ((warp == 0) ? 0 : s_warp[warp - 1]);
                const int suffix_greater = suffix_incl - hist_bin;
                if (above + suffix_incl >= k && above + suffix_greater < k)
                {
                    s_digit = bin;
                    s_above = above + suffix_greater;
                }
                __syncthreads();
                prefix |= static_cast<uint32_t>(s_digit) << shift;
                above = s_above;
                __syncthreads();
            }
            for (int i = bid * 256 + tid; i < n; i += stride)
            {
                const uint32_t key = sample_float_order_key(x[i]);
                if (key >= prefix)
                {
                    const int pos = atomicAdd(out_count, 1);
                    if (pos < max_out)
                    {
                        out_vals[pos] = x[i];
                        out_idx[pos] = i;
                    }
                }
            }
#else
            (void)x; (void)n; (void)k; (void)out_vals; (void)out_idx; (void)out_count;
            (void)max_out;
#endif
        }

        __global__ void sample_gumbel_partial_kernel(
            const float *__restrict__ logits, int n, int base_idx, float inv_temp,
            uint32_t seed_lo, uint32_t seed_hi, float *__restrict__ out_score,
            int *__restrict__ out_idx, float *__restrict__ out_logit)
        {
            __shared__ float sv[256];
            __shared__ float sl[256];
            __shared__ int si[256];
            const int tid = static_cast<int>(threadIdx.x);
            const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            float best = -INFINITY;
            float bestl = -INFINITY;
            int besti = 0x7fffffff;
            for (int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
                 i < n; i += stride)
            {
                const float l = logits[i];
                uint32_t h = sample_mix32(static_cast<uint32_t>(base_idx + i) ^ seed_lo);
                h = sample_mix32(h ^ seed_hi);
                const float u = sample_uniform01(h);
                const float g = -logf(-logf(u));
                const float s = l * inv_temp + g;
                if (s > best || (s == best && i < besti))
                {
                    best = s;
                    besti = i;
                    bestl = l;
                }
            }
            sv[tid] = best;
            si[tid] = besti;
            sl[tid] = bestl;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1)
            {
                if (tid < step)
                {
                    const float b = sv[tid + step];
                    const int ib = si[tid + step];
                    if (b > sv[tid] || (b == sv[tid] && ib < si[tid]))
                    {
                        sv[tid] = b;
                        si[tid] = ib;
                        sl[tid] = sl[tid + step];
                    }
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                const int b = static_cast<int>(blockIdx.x);
                out_score[b] = sv[0];
                out_idx[b] = si[0];
                out_logit[b] = sl[0];
            }
        }

        __global__ void sample_mass_partial_kernel(
            const float *__restrict__ logits, int n, float inv_temp, float cand_logit,
            float *__restrict__ out_stats)
        {
            __shared__ float red[256];
            __shared__ float s_max_all;
            __shared__ float s_max_gt;
            __shared__ float s_sum_all;
            __shared__ float s_sum_gt;
            const int tid = static_cast<int>(threadIdx.x);
            const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int start = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            float ma = -INFINITY;
            float mg = -INFINITY;
            for (int i = start; i < n; i += stride)
            {
                const float l = logits[i];
                if (l > ma)
                    ma = l;
                if (l > cand_logit && l > mg)
                    mg = l;
            }
            red[tid] = ma;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1)
            {
                if (tid < step)
                    red[tid] = fmaxf(red[tid], red[tid + step]);
                __syncthreads();
            }
            if (tid == 0)
                s_max_all = red[0];
            __syncthreads();
            red[tid] = mg;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1)
            {
                if (tid < step)
                    red[tid] = fmaxf(red[tid], red[tid + step]);
                __syncthreads();
            }
            if (tid == 0)
                s_max_gt = red[0];
            __syncthreads();
            float sa = 0.0f;
            float sg = 0.0f;
            for (int i = start; i < n; i += stride)
            {
                const float l = logits[i];
                sa += expf((l - s_max_all) * inv_temp);
                if (l > cand_logit)
                    sg += expf((l - s_max_gt) * inv_temp);
            }
            red[tid] = sa;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1)
            {
                if (tid < step)
                    red[tid] += red[tid + step];
                __syncthreads();
            }
            if (tid == 0)
                s_sum_all = red[0];
            __syncthreads();
            red[tid] = sg;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1)
            {
                if (tid < step)
                    red[tid] += red[tid + step];
                __syncthreads();
            }
            if (tid == 0)
            {
                s_sum_gt = red[0];
                const int b = static_cast<int>(blockIdx.x) * 4;
                out_stats[b + 0] = s_max_all;
                out_stats[b + 1] = s_sum_all;
                out_stats[b + 2] = s_max_gt;
                out_stats[b + 3] = s_sum_gt;
            }
        }

    } // namespace

    void allreduce_sum2(float *out, const float *local, const float *peer, int n, int device,
                        cudaStream_t stream)
    {
        DeviceGuard guard(device, "allreduce_sum2");
        allreduce_sum2_kernel<<<(n + 255) / 256, 256, 0, stream>>>(out, local, peer, n);
        QWEN4_CHECK(cudaGetLastError(), "allreduce_sum2 launch", device);
    }

    void argmax_f32(const float *x, int n, int32_t *out_idx, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "argmax_f32");
        argmax_f32_kernel<false><<<1, 1024, 0, stream>>>(x, n, out_idx, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "argmax_f32 launch", device);
    }

    void argmax_f32_val(const float *x, int n, int32_t *out_idx, float *out_val, int device,
                        cudaStream_t stream)
    {
        DeviceGuard guard(device, "argmax_f32_val");
        argmax_f32_kernel<true><<<1, 1024, 0, stream>>>(x, n, out_idx, out_val);
        QWEN4_CHECK(cudaGetLastError(), "argmax_f32_val launch", device);
    }

    void init_h_from_emb_batch(const float *emb, float *h, int T, int dim, int device,
                               cudaStream_t stream)
    {
        DeviceGuard guard(device, "init_h_from_emb_batch");
        init_h_from_emb_batch_kernel<<<T, 256, 0, stream>>>(emb, h, T, dim);
        QWEN4_CHECK(cudaGetLastError(), "init_h_from_emb_batch launch", device);
    }

    void topk_logits_select(const float *logits, int n, int k, float *out_vals,
                            int32_t *out_idx, int32_t *out_count, int max_out, int device,
                            cudaStream_t stream)
    {
        if (k <= 0 || n <= 0 || max_out < k)
            throw std::invalid_argument("topk_logits_select: invalid shape");
        DeviceGuard guard(device, "topk_logits_select");
        int maxb = 1, nsm = 1;
        QWEN4_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &maxb, topk_logits_select_kernel, 256, 0),
                    "topk_logits_select occupancy", device);
        QWEN4_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device),
                    "topk_logits_select sm count", device);
        int nblocks = maxb * nsm;
        if (nblocks > 64)
            nblocks = 64;
        if (nblocks < 1)
            nblocks = 1;
        void *args[] = {&logits, &n, &k, &out_vals, &out_idx, &out_count, &max_out};
        QWEN4_CHECK(cudaLaunchCooperativeKernel(
                        reinterpret_cast<void *>(topk_logits_select_kernel),
                        dim3(static_cast<unsigned>(nblocks)), dim3(256), args, 0, stream),
                    "topk_logits_select launch", device);
    }

    void sample_gumbel_partial(const float *logits, int n, int base_idx, float inv_temp,
                               unsigned int seed_lo, unsigned int seed_hi, float *out_score,
                               int *out_idx, float *out_logit, int blocks, int device,
                               cudaStream_t stream)
    {
        DeviceGuard guard(device, "sample_gumbel_partial");
        sample_gumbel_partial_kernel<<<blocks, 256, 0, stream>>>(
            logits, n, base_idx, inv_temp, seed_lo, seed_hi, out_score, out_idx, out_logit);
        QWEN4_CHECK(cudaGetLastError(), "sample_gumbel_partial launch", device);
    }

    void sample_mass_partial(const float *logits, int n, float inv_temp, float cand_logit,
                             float *out_stats, int blocks, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "sample_mass_partial");
        sample_mass_partial_kernel<<<blocks, 256, 0, stream>>>(logits, n, inv_temp,
                                                                cand_logit, out_stats);
        QWEN4_CHECK(cudaGetLastError(), "sample_mass_partial launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
