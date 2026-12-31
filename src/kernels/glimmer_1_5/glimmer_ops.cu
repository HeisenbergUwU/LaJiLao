// 优化版模型融合算子与量化内核（FP32/FP16，sm_75，无 sm_80+ 指令）。
// Fused operations and quantized kernels for the optimized model (FP32/FP16,
// sm_75; no sm_80+ instructions).
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"
#include "glimmer_device_common.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "lajilao/kernels/glimmer_1_5/glimmer_kquant.hpp"
namespace q4k_dp4a = ::lajilao::models::glimmer_1_5::kernels::q4k_dp4a;
namespace q6k = ::lajilao::models::glimmer_1_5::kernels::q6k;



namespace fused_ops
{
namespace
{

    constexpr int kGridThreads = 128;     // grid-parallel Q8_1 kernels (4 warps / CTA)
    constexpr int kGridWarps = kGridThreads / 32;
    constexpr int kQ8BlocksPerWarp = 4;   // 8 lanes * 4 elements per 32-element block
    constexpr int kQ8Block = 32;
    constexpr int kLargeThreads = 1024;   // single-block norm kernels (32 warps, one SM)
    constexpr int kSoftcapThreads = 256;
    constexpr int kSoftcapMaxBlocks = 256;
    constexpr size_t kMaxSmemBytes = 48u * 1024u - 128u; // leave room for static shared scratch

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    void check_args(bool cond, const char *op, const char *what, int n)
    {
        if (cond)
            return;
        std::ostringstream msg;
        msg << op << ": " << what << " (n=" << n << ')';
        throw std::invalid_argument(msg.str());
    }

    bool aligned4(const void *p)
    {
        return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
    }

    using namespace glimmer_dev;

    // Quantize one 32-element block using an 8-lane subgroup (4 contiguous
    // elements per lane). Four blocks are handled in parallel per warp, and
    // the reductions need only 3 shuffle steps per value.
    //
    //   amax  = max_lane |v|
    //   d_f32 = amax / 127                    (0 if amax == 0 or d_f32 underflows)
    //   q     = clamp(rn(v * (1 / d_f32)), -127, 127)   (round-to-nearest-even)
    //   d     = half_rn(d_f32)
    //   s     = half_rn(d_f32 * sum_lane(q))
    //   qs    = int8 q, each lane packs its 4 values into one aligned int32 store
    //
    // All 32 lanes of the warp must execute this function (shuffles use the
    // full mask); `valid` masks the final stores per 8-lane subgroup.
    // -----------------------------------------------------------------------
    // Kernels
    // -----------------------------------------------------------------------

    __global__ void quantize_q8_1_kernel(const float *x, block_q8_1 *out, int n)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        const int nblocks = n >> 5;
        const int gwarp = static_cast<int>(blockIdx.x) * nwarps + warp;
        const int b = gwarp * kQ8BlocksPerWarp + (lane >> 3);
        const bool valid = b < nblocks;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid)
        {
            const int idx = (b << 5) + ((lane & 7) << 2);
            const float4 v = load4(x + idx);
            v0 = v.x;
            v1 = v.y;
            v2 = v.z;
            v3 = v.w;
        }
        quant_store_q8_1(v0, v1, v2, v3, out + (valid ? b : 0), lane, valid);
    }

    __global__ void rmsnorm_q8_1_kernel(const float *x, const float *w, block_q8_1 *out, int n,
                                        float eps)
    {
        __shared__ float warp_sums[kLargeThreads / 32];
        const int tid = static_cast<int>(threadIdx.x);
        float sum = 0.0f;
        const int n4 = n >> 2;
        for (int i4 = tid; i4 < n4; i4 += static_cast<int>(blockDim.x))
        {
            const float4 v = load4(x + (i4 << 2));
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
        const float tot = block_reduce_sum(sum, warp_sums, tid);
        const float inv = rsqrtf(tot / static_cast<float>(n) + eps);

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        const int nblocks = n >> 5;
        const int sub = lane & 7;
        for (int b0 = warp * kQ8BlocksPerWarp; b0 < nblocks; b0 += nwarps * kQ8BlocksPerWarp)
        {
            const int b = b0 + (lane >> 3);
            const bool valid = b < nblocks;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid)
            {
                const int idx = (b << 5) + (sub << 2);
                const float4 xv = load4(x + idx);
                const float4 wv = load4(w + idx);
                v0 = xv.x * inv * wv.x;
                v1 = xv.y * inv * wv.y;
                v2 = xv.z * inv * wv.z;
                v3 = xv.w * inv * wv.w;
            }
            quant_store_q8_1(v0, v1, v2, v3, out + (valid ? b : 0), lane, valid);
        }
    }

    __global__ void residual_postnorm_pre_norm_kernel(
        const float *res_in, const float *__restrict__ branch, const float *__restrict__ post_w,
        const float *__restrict__ pre_w, float *res_out, float *__restrict__ pre_out, int n,
        float eps_post, float eps_pre, bool use_smem)
    {
        __shared__ float warp_sums[kLargeThreads / 32];
        extern __shared__ float smem_res[];
        const int tid = static_cast<int>(threadIdx.x);

        float sum_b = 0.0f;
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = branch[i];
            sum_b = fmaf(v, v, sum_b);
        }
        const float tot_b = block_reduce_sum(sum_b, warp_sums, tid);
        const float inv_post = rsqrtf(tot_b / static_cast<float>(n) + eps_post);

        float sum_r = 0.0f;
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float nr = res_in[i] + branch[i] * inv_post * post_w[i];
            res_out[i] = nr;
            if (use_smem)
                smem_res[i] = nr;
            sum_r = fmaf(nr, nr, sum_r);
        }
        const float tot_r = block_reduce_sum(sum_r, warp_sums, tid);
        const float inv_pre = rsqrtf(tot_r / static_cast<float>(n) + eps_pre);

        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = use_smem ? smem_res[i] : res_out[i];
            pre_out[i] = v * inv_pre * pre_w[i];
        }
    }

    __global__ void residual_postnorm_pre_norm_add_q8_1_kernel(
        const float *__restrict__ res_in, const float *__restrict__ branch_a,
        const float *__restrict__ branch_b, const float *__restrict__ post_w,
        const float *__restrict__ pre_w, float *res_out, block_q8_1 *q8_out, int n,
        float eps_post, float eps_pre, bool use_smem)
    {
        __shared__ float warp_sums[kLargeThreads / 32];
        extern __shared__ float smem_res[];
        const int tid = static_cast<int>(threadIdx.x);
        const int nthreads = static_cast<int>(blockDim.x);

        float sum_b = 0.0f;
        for (int i = tid; i < n; i += nthreads)
        {
            const float v = branch_a[i] + (branch_b ? branch_b[i] : 0.0f);
            sum_b = fmaf(v, v, sum_b);
        }
        const float tot_b = block_reduce_sum(sum_b, warp_sums, tid);
        const float inv_post = rsqrtf(tot_b / static_cast<float>(n) + eps_post);

        float sum_r = 0.0f;
        for (int i = tid; i < n; i += nthreads)
        {
            const float v = branch_a[i] + (branch_b ? branch_b[i] : 0.0f);
            const float nr = res_in[i] + v * inv_post * post_w[i];
            res_out[i] = nr;
            if (use_smem)
                smem_res[i] = nr;
            sum_r = fmaf(nr, nr, sum_r);
        }
        const float tot_r = block_reduce_sum(sum_r, warp_sums, tid);
        const float inv_pre = rsqrtf(tot_r / static_cast<float>(n) + eps_pre);

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        const int nblocks = n >> 5;
        const int sub = lane & 7;
        for (int b0 = warp * kQ8BlocksPerWarp; b0 < nblocks; b0 += nwarps * kQ8BlocksPerWarp)
        {
            const int b = b0 + (lane >> 3);
            const bool valid = b < nblocks;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid)
            {
                const int idx = (b << 5) + (sub << 2);
                const float4 rv = use_smem ? load4(smem_res + idx) : load4(res_out + idx);
                const float4 wv = load4(pre_w + idx);
                v0 = rv.x * inv_pre * wv.x;
                v1 = rv.y * inv_pre * wv.y;
                v2 = rv.z * inv_pre * wv.z;
                v3 = rv.w * inv_pre * wv.w;
            }
            quant_store_q8_1(v0, v1, v2, v3, q8_out + (valid ? b : 0), lane, valid);
        }
    }

    __global__ void attn_gate_q8_1_kernel(const float *attn_in, const float *gate,
                                          block_q8_1 *out, int n)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        const int nblocks = n >> 5;
        const int gwarp = static_cast<int>(blockIdx.x) * nwarps + warp;
        const int b = gwarp * kQ8BlocksPerWarp + (lane >> 3);
        const bool valid = b < nblocks;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid)
        {
            const int idx = (b << 5) + ((lane & 7) << 2);
            const float4 a = load4(attn_in + idx);
            const float4 g = load4(gate + idx);
            v0 = a.x / (1.0f + expf(-g.x));
            v1 = a.y / (1.0f + expf(-g.y));
            v2 = a.z / (1.0f + expf(-g.z));
            v3 = a.w / (1.0f + expf(-g.w));
        }
        quant_store_q8_1(v0, v1, v2, v3, out + (valid ? b : 0), lane, valid);
    }

    __global__ void swiglu_q8_1_kernel(const float *gate, const float *up, block_q8_1 *out, int n)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        const int nblocks = n >> 5;
        const int gwarp = static_cast<int>(blockIdx.x) * nwarps + warp;
        const int b = gwarp * kQ8BlocksPerWarp + (lane >> 3);
        const bool valid = b < nblocks;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid)
        {
            const int idx = (b << 5) + ((lane & 7) << 2);
            const float4 gv = load4(gate + idx);
            const float4 uv = load4(up + idx);
            const float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
            v0 = (g0 / (1.0f + expf(-g0))) * uv.x;
            v1 = (g1 / (1.0f + expf(-g1))) * uv.y;
            v2 = (g2 / (1.0f + expf(-g2))) * uv.z;
            v3 = (g3 / (1.0f + expf(-g3))) * uv.w;
        }
        quant_store_q8_1(v0, v1, v2, v3, out + (valid ? b : 0), lane, valid);
    }

    // Persistent per-module scratch for the single-kernel multi-block argmax.
    // Reset to zero by the last finishing block before the kernel exits, so the
    // next launch on the same stream starts clean. Not safe for concurrent
    // invocations on different streams of the same device (documented).
    __device__ unsigned long long g_argmax_key = 0ULL;
    __device__ unsigned int g_argmax_blocks_done = 0u;

    // Encode (float value, index) into a 64-bit key whose unsigned maximum is
    // the argmax with smallest-index tie-breaking:
    //   top 32 bits: order-preserving float bit pattern (with -0 normalized to +0)
    //   low 32 bits: 0xffffffff - index (smaller index -> larger low word)
    __device__ __forceinline__ unsigned long long encode_argmax_key(float v, int idx)
    {
        uint32_t bits = __float_as_uint(v);
        if (v == 0.0f)
            bits = 0u; // treat -0.0f and +0.0f as equal (tie keeps smaller index)
        const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        return (static_cast<unsigned long long>(ord) << 32) |
               static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(idx));
    }

    __device__ __forceinline__ int decode_argmax_key(unsigned long long key)
    {
        return static_cast<int>(0xffffffffu - static_cast<uint32_t>(key & 0xffffffffULL));
    }

    __device__ __forceinline__ float decode_argmax_value(unsigned long long key)
    {
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        const uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
        return __uint_as_float(bits);
    }

    __global__ void combine_split_argmax_kernel(const float *__restrict__ val_lo,
                                                const int32_t *__restrict__ idx_lo,
                                                const float *__restrict__ val_hi,
                                                const int32_t *__restrict__ idx_hi, int T,
                                                int hi_offset, int32_t *__restrict__ out_idx)
    {
        const int t = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
        if (t >= T)
            return;
        const float a = val_lo[t];
        const int32_t ia = idx_lo[t];
        const float b = val_hi[t];
        const int32_t ib = idx_hi[t] + hi_offset;
        const bool take_hi = (b > a) || (b == a && ib < ia);
        out_idx[t] = take_hi ? ib : ia;
    }

    __global__ void softcap_scale_argmax_kernel(const float *logits, float *logits_out, int n,
                                                float scale, float softcap, int32_t *out_idx,
                                                float *out_val)
    {
        __shared__ float s_val[kSoftcapThreads];
        __shared__ int s_idx[kSoftcapThreads];
        const int tid = static_cast<int>(threadIdx.x);
        const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
        const int start = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        if (softcap > 0.0f)
        {
            for (int i = start; i < n; i += stride)
            {
                float v = logits[i] * scale;
                v = softcap * tanhf(v / softcap);
                if (logits_out != nullptr)
                    logits_out[i] = v;
                if (v > best_v || (v == best_v && i < best_i))
                {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        else
        {
            for (int i = start; i < n; i += stride)
            {
                const float v = logits[i] * scale;
                if (logits_out != nullptr)
                    logits_out[i] = v;
                if (v > best_v || (v == best_v && i < best_i))
                {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                const float ov = s_val[tid + s];
                const int oi = s_idx[tid + s];
                const float mv = s_val[tid];
                const int mi = s_idx[tid];
                if (ov > mv || (ov == mv && oi < mi))
                {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            const unsigned long long key = encode_argmax_key(s_val[0], s_idx[0]);
            atomicMax(&g_argmax_key, key);
            __threadfence();
            const unsigned int done = atomicAdd(&g_argmax_blocks_done, 1u);
            if (done == gridDim.x - 1u)
            {
                const unsigned long long final_key = atomicExch(&g_argmax_key, 0ULL);
                out_idx[0] = decode_argmax_key(final_key);
                if (out_val)
                    out_val[0] = decode_argmax_value(final_key);
                atomicExch(&g_argmax_blocks_done, 0u);
            }
        }
    }

    // -----------------------------------------------------------------------
    // GPU top-p / temperature sampling kernel (single CTA, no host sync).
    // -----------------------------------------------------------------------
    __device__ __forceinline__ unsigned long long splitmix64(unsigned long long x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    __global__ void __launch_bounds__(kLargeThreads)
        sample_token_kernel(const float *__restrict__ logits, int n, float inv_t, float top_p,
                            int top_k, unsigned long long seed, int32_t *__restrict__ out_idx)
    {
        __shared__ float s_val[kLargeThreads / 32];
        __shared__ int s_idx[kLargeThreads / 32];
        const int tid = static_cast<int>(threadIdx.x);
        const int nthreads = static_cast<int>(blockDim.x);

        // Pass 1: max logit (scaling by inv_t > 0 preserves ordering).
        float local_max = -INFINITY;
        for (int i = tid; i < n; i += nthreads)
            local_max = fmaxf(local_max, logits[i]);
        const float max_logit = block_reduce_max(local_max, s_val, tid);
        const float max_scaled = max_logit * inv_t;

        // Pass 2: total probability mass in scaled logit space.
        float local_sum = 0.0f;
        for (int i = tid; i < n; i += nthreads)
            local_sum += expf(logits[i] * inv_t - max_scaled);
        const float total = block_reduce_sum(local_sum, s_val, tid);
        const float target = top_p * total;

        // Find the highest scaled-logit cutoff whose tail mass >= target.
        // exp(-80) ~ 1.8e-35 is far below float32 relevance, so [max-80, max]
        // bounds the nucleus threshold for all practical top_p values.
        float lo = max_scaled - 80.0f;
        float hi = max_scaled;
        for (int it = 0; it < 24; ++it)
        {
            const float mid = 0.5f * (lo + hi);
            float acc = 0.0f;
            for (int i = tid; i < n; i += nthreads)
            {
                const float v = logits[i] * inv_t;
                if (v >= mid)
                    acc += expf(v - max_scaled);
            }
            const float tail = block_reduce_sum(acc, s_val, tid);
            if (tail >= target)
                lo = mid;
            else
                hi = mid;
        }
        float cutoff = lo;
        // Optional top-k cutoff: find the largest scaled-logit threshold that
        // still retains at least top_k tokens, then keep the stricter cutoff.
        if (top_k > 0 && top_k < n)
        {
            float klo = max_scaled - 80.0f;
            float khi = max_scaled;
            for (int it = 0; it < 24; ++it)
            {
                const float mid = 0.5f * (klo + khi);
                float cnt = 0.0f;
                for (int i = tid; i < n; i += nthreads)
                {
                    if (logits[i] * inv_t >= mid)
                        cnt += 1.0f;
                }
                const float kept = block_reduce_sum(cnt, s_val, tid);
                if (kept >= static_cast<float>(top_k))
                    klo = mid;
                else
                    khi = mid;
            }
            cutoff = fmaxf(cutoff, klo);
        }

        // Gumbel-max sampling over the kept nucleus (exact categorical draw
        // without a host-side sort or cumulative scan).
        float best = -INFINITY;
        int best_i = 0x7fffffff;
        for (int i = tid; i < n; i += nthreads)
        {
            const float v = logits[i] * inv_t;
            if (v >= cutoff)
            {
                const unsigned long long h =
                    splitmix64(seed ^ (static_cast<unsigned long long>(i) *
                                       0x9e3779b97f4a7c15ULL));
                // 24 random bits -> uniform in (0, 1); clamp away exact 0/1.
                float u = static_cast<float>((h >> 40) + 1ULL) * (1.0f / 16777217.0f);
                u = fminf(fmaxf(u, 1.0e-7f), 1.0f - 1.0e-7f);
                const float g = -logf(-logf(u));
                const float score = v + g;
                if (score > best || (score == best && i < best_i))
                {
                    best = score;
                    best_i = i;
                }
            }
        }

        // Block-wide argmax on (score, smallest index).
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i))
            {
                best = ov;
                best_i = oi;
            }
        }
        if (lane == 0)
        {
            s_val[warp] = best;
            s_idx[warp] = best_i;
        }
        __syncthreads();
        if (warp == 0)
        {
            const int nwarps = nthreads >> 5;
            float wb = (lane < nwarps) ? s_val[lane] : -INFINITY;
            int wi = (lane < nwarps) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, off);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wb || (ov == wb && oi < wi))
                {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0)
                out_idx[0] = wi;
        }
    }

} // namespace

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------

void quantize_q8_1(const float *x, block_q8_1 *out, int n, cudaStream_t stream)
{
    check_args(n > 0, "quantize_q8_1", "n must be positive", n);
    check_args((n & (kQ8Block - 1)) == 0, "quantize_q8_1", "n must be a multiple of 32", n);
    check_args(x != nullptr && out != nullptr, "quantize_q8_1", "x and out must be non-null", n);
    check_args(aligned4(out), "quantize_q8_1", "out must be 4-byte aligned", n);
    const int nblocks = n / kQ8Block;
    const int blocks_per_cta = kGridWarps * kQ8BlocksPerWarp;
    const int grid = (nblocks + blocks_per_cta - 1) / blocks_per_cta;
    quantize_q8_1_kernel<<<grid, kGridThreads, 0, stream>>>(x, out, n);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "quantize_q8_1", n);
}

void rmsnorm_q8_1(const float *x, const float *w, block_q8_1 *out, int n, float eps,
                  cudaStream_t stream)
{
    check_args(n > 0, "rmsnorm_q8_1", "n must be positive", n);
    check_args((n & (kQ8Block - 1)) == 0, "rmsnorm_q8_1", "n must be a multiple of 32", n);
    check_args(x != nullptr && w != nullptr && out != nullptr, "rmsnorm_q8_1",
               "x, w and out must be non-null", n);
    check_args(aligned4(out), "rmsnorm_q8_1", "out must be 4-byte aligned", n);
    rmsnorm_q8_1_kernel<<<1, kLargeThreads, 0, stream>>>(x, w, out, n, eps);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "rmsnorm_q8_1", n);
}

void residual_postnorm_pre_norm(const float *res_in, const float *branch, const float *post_w,
                                const float *pre_w, float *res_out, float *pre_out, int n,
                                float eps_post, float eps_pre, cudaStream_t stream)
{
    check_args(n > 0, "residual_postnorm_pre_norm", "n must be positive", n);
    check_args(res_in != nullptr && branch != nullptr && post_w != nullptr && pre_w != nullptr &&
                   res_out != nullptr && pre_out != nullptr,
               "residual_postnorm_pre_norm", "all pointers must be non-null", n);
    const size_t smem_bytes = static_cast<size_t>(n) * sizeof(float);
    const bool use_smem = smem_bytes <= kMaxSmemBytes;
    residual_postnorm_pre_norm_kernel<<<1, kLargeThreads, use_smem ? smem_bytes : 0, stream>>>(
        res_in, branch, post_w, pre_w, res_out, pre_out, n, eps_post, eps_pre, use_smem);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "residual_postnorm_pre_norm", n);
}

void residual_postnorm_pre_norm_add_q8_1(const float *res_in, const float *branch_a,
                                         const float *branch_b, const float *post_w,
                                         const float *pre_w, float *res_out,
                                         block_q8_1 *q8_out, int n, float eps_post,
                                         float eps_pre, cudaStream_t stream)
{
    check_args(n > 0, "residual_postnorm_pre_norm_add_q8_1", "n must be positive", n);
    check_args((n & (kQ8Block - 1)) == 0, "residual_postnorm_pre_norm_add_q8_1",
               "n must be a multiple of 32", n);
    check_args(res_in != nullptr && branch_a != nullptr && post_w != nullptr &&
                   pre_w != nullptr && res_out != nullptr && q8_out != nullptr,
               "residual_postnorm_pre_norm_add_q8_1", "required pointer is null", n);
    const size_t smem_bytes = static_cast<size_t>(n) * sizeof(float);
    const bool use_smem = smem_bytes <= kMaxSmemBytes;
    residual_postnorm_pre_norm_add_q8_1_kernel<<<1, kLargeThreads,
                                                  use_smem ? smem_bytes : 0, stream>>>(
        res_in, branch_a, branch_b, post_w, pre_w, res_out, q8_out, n, eps_post, eps_pre,
        use_smem);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "residual_postnorm_pre_norm_add_q8_1", n);
}

void attn_gate_q8_1(const float *attn_in, const float *gate, block_q8_1 *out, int n,
                    cudaStream_t stream)
{
    check_args(n > 0, "attn_gate_q8_1", "n must be positive", n);
    check_args((n & (kQ8Block - 1)) == 0, "attn_gate_q8_1", "n must be a multiple of 32", n);
    check_args(attn_in != nullptr && gate != nullptr && out != nullptr, "attn_gate_q8_1",
               "attn_in, gate and out must be non-null", n);
    check_args(aligned4(out), "attn_gate_q8_1", "out must be 4-byte aligned", n);
    const int nblocks = n / kQ8Block;
    const int blocks_per_cta = kGridWarps * kQ8BlocksPerWarp;
    const int grid = (nblocks + blocks_per_cta - 1) / blocks_per_cta;
    attn_gate_q8_1_kernel<<<grid, kGridThreads, 0, stream>>>(attn_in, gate, out, n);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "attn_gate_q8_1", n);
}

void swiglu_q8_1(const float *gate, const float *up, block_q8_1 *out, int n, cudaStream_t stream)
{
    check_args(n > 0, "swiglu_q8_1", "n must be positive", n);
    check_args((n & (kQ8Block - 1)) == 0, "swiglu_q8_1", "n must be a multiple of 32", n);
    check_args(gate != nullptr && up != nullptr && out != nullptr, "swiglu_q8_1",
               "gate, up and out must be non-null", n);
    check_args(aligned4(out), "swiglu_q8_1", "out must be 4-byte aligned", n);
    const int nblocks = n / kQ8Block;
    const int blocks_per_cta = kGridWarps * kQ8BlocksPerWarp;
    const int grid = (nblocks + blocks_per_cta - 1) / blocks_per_cta;
    swiglu_q8_1_kernel<<<grid, kGridThreads, 0, stream>>>(gate, up, out, n);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "swiglu_q8_1", n);
}

void softcap_scale_argmax(const float *logits, float *logits_out, int n, float scale,
                          float softcap, int32_t *out_idx, cudaStream_t stream)
{
    check_args(n > 0, "softcap_scale_argmax", "n must be positive", n);
    check_args(logits != nullptr && out_idx != nullptr, "softcap_scale_argmax",
               "logits and out_idx must be non-null", n);
    const int blocks_needed = (n + kSoftcapThreads - 1) / kSoftcapThreads;
    const int grid = std::min(blocks_needed, kSoftcapMaxBlocks);
    softcap_scale_argmax_kernel<<<grid, kSoftcapThreads, 0, stream>>>(logits, logits_out, n, scale,
                                                                     softcap, out_idx, nullptr);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "softcap_scale_argmax", n);
}

void softcap_scale_argmax_val(const float *logits, float *logits_out, int n, float scale,
                              float softcap, float *out_val, int32_t *out_idx,
                              cudaStream_t stream)
{
    check_args(n > 0, "softcap_scale_argmax_val", "n must be positive", n);
    check_args(logits != nullptr && out_val != nullptr && out_idx != nullptr,
               "softcap_scale_argmax_val", "logits, out_val and out_idx must be non-null", n);
    const int blocks_needed = (n + kSoftcapThreads - 1) / kSoftcapThreads;
    const int grid = std::min(blocks_needed, kSoftcapMaxBlocks);
    softcap_scale_argmax_kernel<<<grid, kSoftcapThreads, 0, stream>>>(
        logits, logits_out, n, scale, softcap, out_idx, out_val);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "softcap_scale_argmax_val", n);
}

void combine_split_argmax(const float *val_lo, const int32_t *idx_lo, const float *val_hi,
                          const int32_t *idx_hi, int T, int hi_offset, int32_t *out_idx,
                          cudaStream_t stream)
{
    check_args(T > 0, "combine_split_argmax", "T must be positive", T);
    check_args(val_lo && idx_lo && val_hi && idx_hi && out_idx, "combine_split_argmax",
               "all pointers must be non-null", T);
    const int threads = 256;
    const int blocks = (T + threads - 1) / threads;
    combine_split_argmax_kernel<<<blocks, threads, 0, stream>>>(
        val_lo, idx_lo, val_hi, idx_hi, T, hi_offset, out_idx);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "combine_split_argmax", T);
}

void sample_token_gpu(const float *logits, int n, float temperature, float top_p, int top_k,
                      uint64_t seed, int32_t *out_idx, cudaStream_t stream)
{
    check_args(n > 0, "sample_token_gpu", "n must be positive", n);
    check_args(logits != nullptr && out_idx != nullptr, "sample_token_gpu",
               "logits and out_idx must be non-null", n);
    check_args(std::isfinite(temperature) && temperature > 0.0f, "sample_token_gpu",
               "temperature must be finite and > 0", n);
    check_args(std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f, "sample_token_gpu",
               "top_p must be in (0, 1]", n);
    check_args(top_k >= 0 && top_k <= 1024, "sample_token_gpu",
               "top_k must be in [0, 1024]", n);
    sample_token_kernel<<<1, kLargeThreads, 0, stream>>>(logits, n, 1.0f / temperature, top_p,
                                                         top_k,
                                                         static_cast<unsigned long long>(seed),
                                                         out_idx);
    FUSED_OPS_CUDA_CHECK(cudaGetLastError(), "sample_token_gpu", n);
}

} // namespace fused_ops


namespace batch_fused_ops
{
namespace
{

    constexpr int kThreads = 256;
    constexpr int kQ8BlocksPerWarp = 4;
    constexpr int kWarps = kThreads / 32;
    constexpr size_t kMaxSmemBytes = 48u * 1024u - 128u;

    void check(bool cond, const char *op, const char *what)
    {
        if (!cond)
        {
            std::ostringstream msg;
            msg << op << ": " << what;
            throw std::invalid_argument(msg.str());
        }
    }

    using namespace glimmer_dev;

    __global__ void rmsnorm_q8_1_batch_kernel(const float *x, const float *w,
                                              fused_ops::block_q8_1 *out, int n, float eps)
    {
        __shared__ float warp_sums[kWarps];
        const int row = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const float *xr = x + static_cast<size_t>(row) * n;
        fused_ops::block_q8_1 *orow = out + static_cast<size_t>(row) * (n >> 5);

        float sum = 0.0f;
        const int n4 = n >> 2;
        for (int i4 = tid; i4 < n4; i4 += kThreads)
        {
            const float4 v = load4(xr + (i4 << 2));
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
        const float tot = block_reduce_sum(sum, warp_sums, tid);
        const float inv = rsqrtf(tot / static_cast<float>(n) + eps);

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int sub = lane & 7;
        const int nblocks = n >> 5;
        for (int b0 = warp * kQ8BlocksPerWarp; b0 < nblocks; b0 += kWarps * kQ8BlocksPerWarp)
        {
            const int b = b0 + (lane >> 3);
            const bool valid = b < nblocks;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid)
            {
                const int idx = (b << 5) + (sub << 2);
                const float4 xv = load4(xr + idx);
                const float4 wv = load4(w + idx);
                v0 = xv.x * inv * wv.x;
                v1 = xv.y * inv * wv.y;
                v2 = xv.z * inv * wv.z;
                v3 = xv.w * inv * wv.w;
            }
            quant_store_q8_1(v0, v1, v2, v3, orow + (valid ? b : 0), lane, valid);
        }
    }

    __global__ void residual_prenorm_q8_1_batch_kernel(
        const float *res_in, const float *branch, const float *branch_b, const float *post_w,
        const float *pre_w, float *res_out, fused_ops::block_q8_1 *out, int n, float eps_post,
        float eps_pre)
    {
        __shared__ float warp_sums[kWarps];
        extern __shared__ float smem[];
        const int row = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const size_t base = static_cast<size_t>(row) * n;
        const float *ri = res_in + base;
        const float *br = branch + base;
        const float *bb = branch_b ? branch_b + base : nullptr;
        float *ro = res_out + base;
        fused_ops::block_q8_1 *orow = out + static_cast<size_t>(row) * (n >> 5);

        float sum_b = 0.0f;
        for (int i = tid; i < n; i += kThreads)
        {
            const float v = br[i] + (bb ? bb[i] : 0.0f);
            sum_b = fmaf(v, v, sum_b);
        }
        const float tot_b = block_reduce_sum(sum_b, warp_sums, tid);
        const float inv_post = rsqrtf(tot_b / static_cast<float>(n) + eps_post);

        float sum_r = 0.0f;
        for (int i = tid; i < n; i += kThreads)
        {
            const float v = br[i] + (bb ? bb[i] : 0.0f);
            const float nr = ri[i] + v * inv_post * post_w[i];
            ro[i] = nr;
            smem[i] = nr;
            sum_r = fmaf(nr, nr, sum_r);
        }
        const float tot_r = block_reduce_sum(sum_r, warp_sums, tid);
        const float inv_pre = rsqrtf(tot_r / static_cast<float>(n) + eps_pre);

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int sub = lane & 7;
        const int nblocks = n >> 5;
        for (int b0 = warp * kQ8BlocksPerWarp; b0 < nblocks; b0 += kWarps * kQ8BlocksPerWarp)
        {
            const int b = b0 + (lane >> 3);
            const bool valid = b < nblocks;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid)
            {
                const int idx = (b << 5) + (sub << 2);
                const float4 rv = load4(smem + idx);
                const float4 wv = load4(pre_w + idx);
                v0 = rv.x * inv_pre * wv.x;
                v1 = rv.y * inv_pre * wv.y;
                v2 = rv.z * inv_pre * wv.z;
                v3 = rv.w * inv_pre * wv.w;
            }
            quant_store_q8_1(v0, v1, v2, v3, orow + (valid ? b : 0), lane, valid);
        }
    }

    __global__ void attn_gate_q8_1_batch_kernel(const float *attn_in, const float *gate,
                                                fused_ops::block_q8_1 *out, int n)
    {
        const int row = static_cast<int>(blockIdx.y);
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nblocks = n >> 5;
        const int gwarp = static_cast<int>(blockIdx.x) * kWarps + warp;
        const int b = gwarp * kQ8BlocksPerWarp + (lane >> 3);
        const bool valid = b < nblocks;
        const size_t base = static_cast<size_t>(row) * n;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid)
        {
            const int idx = (b << 5) + ((lane & 7) << 2);
            const float4 a = load4(attn_in + base + idx);
            const float4 g = load4(gate + base + idx);
            v0 = a.x / (1.0f + expf(-g.x));
            v1 = a.y / (1.0f + expf(-g.y));
            v2 = a.z / (1.0f + expf(-g.z));
            v3 = a.w / (1.0f + expf(-g.w));
        }
        fused_ops::block_q8_1 *orow = out + static_cast<size_t>(row) * nblocks;
        quant_store_q8_1(v0, v1, v2, v3, orow + (valid ? b : 0), lane, valid);
    }

    __global__ void swiglu_q8_1_batch_kernel(const float *gate, const float *up,
                                             fused_ops::block_q8_1 *out, int n)
    {
        const int row = static_cast<int>(blockIdx.y);
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nblocks = n >> 5;
        const int gwarp = static_cast<int>(blockIdx.x) * kWarps + warp;
        const int b = gwarp * kQ8BlocksPerWarp + (lane >> 3);
        const bool valid = b < nblocks;
        const size_t base = static_cast<size_t>(row) * n;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid)
        {
            const int idx = (b << 5) + ((lane & 7) << 2);
            const float4 gv = load4(gate + base + idx);
            const float4 uv = load4(up + base + idx);
            const float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
            v0 = (g0 / (1.0f + expf(-g0))) * uv.x;
            v1 = (g1 / (1.0f + expf(-g1))) * uv.y;
            v2 = (g2 / (1.0f + expf(-g2))) * uv.z;
            v3 = (g3 / (1.0f + expf(-g3))) * uv.w;
        }
        fused_ops::block_q8_1 *orow = out + static_cast<size_t>(row) * nblocks;
        quant_store_q8_1(v0, v1, v2, v3, orow + (valid ? b : 0), lane, valid);
    }

    __global__ void residual_postnorm_batch_kernel(const float *branch, const float *branch_b,
                                                   const float *post_w, float *res, int n,
                                                   float eps)
    {
        __shared__ float warp_sums[kWarps];
        const int row = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const size_t base = static_cast<size_t>(row) * n;
        const float *br = branch + base;
        const float *bb = branch_b ? branch_b + base : nullptr;
        float *rr = res + base;
        float sum = 0.0f;
        for (int i = tid; i < n; i += kThreads)
        {
            const float v = br[i] + (bb ? bb[i] : 0.0f);
            sum = fmaf(v, v, sum);
        }
        const float tot = block_reduce_sum(sum, warp_sums, tid);
        const float inv = rsqrtf(tot / static_cast<float>(n) + eps);
        for (int i = tid; i < n; i += kThreads)
        {
            const float v = br[i] + (bb ? bb[i] : 0.0f);
            rr[i] += v * inv * post_w[i];
        }
    }

    __global__ void softcap_argmax_batch_kernel(const float *logits, float *logits_out, int T,
                                                int n, float scale, float softcap,
                                                int32_t *out_idx, float *out_val)
    {
        __shared__ float s_val[kThreads];
        __shared__ int s_idx[kThreads];
        const int row = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const size_t base = static_cast<size_t>(row) * n;
        const float *lr = logits + base;
        float *lo = logits_out ? logits_out + base : nullptr;
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        if (softcap > 0.0f)
        {
            for (int i = tid; i < n; i += kThreads)
            {
                float v = lr[i] * scale;
                v = softcap * tanhf(v / softcap);
                if (lo)
                    lo[i] = v;
                if (v > best_v || (v == best_v && i < best_i))
                {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        else
        {
            for (int i = tid; i < n; i += kThreads)
            {
                const float v = lr[i] * scale;
                if (lo)
                    lo[i] = v;
                if (v > best_v || (v == best_v && i < best_i))
                {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (int s = kThreads / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                const float ov = s_val[tid + s];
                const int oi = s_idx[tid + s];
                const float mv = s_val[tid];
                const int mi = s_idx[tid];
                if (ov > mv || (ov == mv && oi < mi))
                {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            out_idx[row] = s_idx[0];
            if (out_val)
                out_val[row] = s_val[0];
        }
        (void)T;
    }

    void check_cuda(cudaError_t err, const char *op)
    {
        if (err == cudaSuccess)
            return;
        std::ostringstream msg;
        msg << op << ": " << cudaGetErrorString(err);
        throw std::runtime_error(msg.str());
    }
} // namespace

void rmsnorm_q8_1_batch(const float *x, const float *w, fused_ops::block_q8_1 *out, int T,
                        int n, float eps, cudaStream_t stream)
{
    check(T > 0 && n > 0 && (n % 32) == 0 && x && w && out, "rmsnorm_q8_1_batch",
          "invalid arguments");
    rmsnorm_q8_1_batch_kernel<<<T, kThreads, 0, stream>>>(x, w, out, n, eps);
    check_cuda(cudaGetLastError(), "rmsnorm_q8_1_batch");
}

void residual_postnorm_pre_norm_q8_1_batch(const float *res_in, const float *branch,
                                           const float *post_w, const float *pre_w,
                                           float *res_out, fused_ops::block_q8_1 *q8_out, int T,
                                           int n, float eps_post, float eps_pre,
                                           cudaStream_t stream)
{
    check(T > 0 && n > 0 && (n % 32) == 0 && res_in && branch && post_w && pre_w && res_out &&
              q8_out,
          "residual_postnorm_pre_norm_q8_1_batch", "invalid arguments");
    const size_t smem = static_cast<size_t>(n) * sizeof(float);
    if (smem > kMaxSmemBytes)
        throw std::invalid_argument("residual_postnorm_pre_norm_q8_1_batch: n too large for smem");
    residual_prenorm_q8_1_batch_kernel<<<T, kThreads, smem, stream>>>(
        res_in, branch, nullptr, post_w, pre_w, res_out, q8_out, n, eps_post, eps_pre);
    check_cuda(cudaGetLastError(), "residual_postnorm_pre_norm_q8_1_batch");
}

void residual_postnorm_pre_norm_add_q8_1_batch(
    const float *res_in, const float *branch_a, const float *branch_b, const float *post_w,
    const float *pre_w, float *res_out, fused_ops::block_q8_1 *q8_out, int T, int n,
    float eps_post, float eps_pre, cudaStream_t stream)
{
    check(T > 0 && n > 0 && (n % 32) == 0 && res_in && branch_a && post_w && pre_w && res_out &&
              q8_out,
          "residual_postnorm_pre_norm_add_q8_1_batch", "invalid arguments");
    const size_t smem = static_cast<size_t>(n) * sizeof(float);
    if (smem > kMaxSmemBytes)
        throw std::invalid_argument(
            "residual_postnorm_pre_norm_add_q8_1_batch: n too large for smem");
    residual_prenorm_q8_1_batch_kernel<<<T, kThreads, smem, stream>>>(
        res_in, branch_a, branch_b, post_w, pre_w, res_out, q8_out, n, eps_post, eps_pre);
    check_cuda(cudaGetLastError(), "residual_postnorm_pre_norm_add_q8_1_batch");
}

void attn_gate_q8_1_batch(const float *attn_in, const float *gate, fused_ops::block_q8_1 *out,
                          int T, int n, cudaStream_t stream)
{
    check(T > 0 && n > 0 && (n % 32) == 0 && attn_in && gate && out, "attn_gate_q8_1_batch",
          "invalid arguments");
    const int nblocks = n / 32;
    const int per_cta = kWarps * kQ8BlocksPerWarp;
    const int gx = (nblocks + per_cta - 1) / per_cta;
    dim3 grid(gx, T);
    attn_gate_q8_1_batch_kernel<<<grid, kThreads, 0, stream>>>(attn_in, gate, out, n);
    check_cuda(cudaGetLastError(), "attn_gate_q8_1_batch");
}

void swiglu_q8_1_batch(const float *gate, const float *up, fused_ops::block_q8_1 *out, int T,
                       int n, cudaStream_t stream)
{
    check(T > 0 && n > 0 && (n % 32) == 0 && gate && up && out, "swiglu_q8_1_batch",
          "invalid arguments");
    const int nblocks = n / 32;
    const int per_cta = kWarps * kQ8BlocksPerWarp;
    const int gx = (nblocks + per_cta - 1) / per_cta;
    dim3 grid(gx, T);
    swiglu_q8_1_batch_kernel<<<grid, kThreads, 0, stream>>>(gate, up, out, n);
    check_cuda(cudaGetLastError(), "swiglu_q8_1_batch");
}

void residual_postnorm_batch(const float *branch, const float *post_w, float *res, int T,
                             int n, float eps, cudaStream_t stream)
{
    check(T > 0 && n > 0 && branch && post_w && res, "residual_postnorm_batch",
          "invalid arguments");
    residual_postnorm_batch_kernel<<<T, kThreads, 0, stream>>>(branch, nullptr, post_w, res, n,
                                                              eps);
    check_cuda(cudaGetLastError(), "residual_postnorm_batch");
}

void residual_postnorm_add_batch(const float *branch_a, const float *branch_b,
                                 const float *post_w, float *res, int T, int n, float eps,
                                 cudaStream_t stream)
{
    check(T > 0 && n > 0 && branch_a && post_w && res, "residual_postnorm_add_batch",
          "invalid arguments");
    residual_postnorm_batch_kernel<<<T, kThreads, 0, stream>>>(branch_a, branch_b, post_w, res,
                                                              n, eps);
    check_cuda(cudaGetLastError(), "residual_postnorm_add_batch");
}

void softcap_scale_argmax_batch(const float *logits, float *logits_out, int T, int n,
                                float scale, float softcap, int32_t *out_idx,
                                cudaStream_t stream)
{
    check(T > 0 && n > 0 && logits && out_idx, "softcap_scale_argmax_batch",
          "invalid arguments");
    softcap_argmax_batch_kernel<<<T, kThreads, 0, stream>>>(logits, logits_out, T, n, scale,
                                                           softcap, out_idx, nullptr);
    check_cuda(cudaGetLastError(), "softcap_scale_argmax_batch");
}

void softcap_scale_argmax_batch_val(const float *logits, float *logits_out, int T, int n,
                                    float scale, float softcap, float *out_val,
                                    int32_t *out_idx, cudaStream_t stream)
{
    check(T > 0 && n > 0 && logits && out_val && out_idx,
          "softcap_scale_argmax_batch_val", "invalid arguments");
    softcap_argmax_batch_kernel<<<T, kThreads, 0, stream>>>(logits, logits_out, T, n, scale,
                                                           softcap, out_idx, out_val);
    check_cuda(cudaGetLastError(), "softcap_scale_argmax_batch_val");
}

} // namespace batch_fused_ops
namespace glimmer_kernels
{
namespace
{
    inline void check_cuda(cudaError_t err, const char *op)
    {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("glimmer_kernels CUDA error in ") + op + ": " +
                                     cudaGetErrorString(err));
    }

    using glimmer_dev::decode_k4_scale_min;

    using glimmer_dev::warp_reduce_sum;

    __global__ void f16_to_f32_kernel(const __half *__restrict__ x, float *__restrict__ y, int n)
    {
        const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
        if (i < n)
            y[i] = __half2float(x[i]);
    }

    __global__ void q4k_dequant_tile_kernel(const uint8_t *__restrict__ src,
                                            __half *__restrict__ dst,
                                            int src_row0, const int32_t *src_row0_dev,
                                            int k, int rows)
    {
        const int local_row = static_cast<int>(blockIdx.x);
        if (local_row >= rows)
            return;
        const int r = (src_row0_dev ? *src_row0_dev : src_row0) + local_row;
        const int tid = static_cast<int>(threadIdx.x);
        const int nb = k / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * 144u;
        const uint8_t *row = src + static_cast<size_t>(r) * row_bytes;
        __half *out = dst + static_cast<size_t>(local_row) * static_cast<size_t>(k);
        const int j = tid >> 5;
        const int lane = tid & 31;
        const int g = j >> 1;
        const bool high = (j & 1) != 0;
        for (int b = 0; b < nb; ++b)
        {
            const uint8_t *blk = row + static_cast<size_t>(b) * 144u;
            const float d = __half2float(*reinterpret_cast<const __half *>(blk));
            const float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));
            int s = 0, m = 0;
            decode_k4_scale_min(j, blk + 4, s, m);
            const uint8_t byte = blk[16 + g * 32 + lane];
            const int q = high ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0Fu);
            out[static_cast<size_t>(b) * 256u + static_cast<size_t>(j) * 32u +
                static_cast<size_t>(lane)] =
                __float2half_rn(d * static_cast<float>(s) * static_cast<float>(q) -
                                dmin * static_cast<float>(m));
        }
    }

    __device__ __forceinline__ float block_rmsnorm_inv(float sum, int n, float eps,
                                                       float *warp_sum, float &inv_out, int lane,
                                                       int warp)
    {
        sum = warp_reduce_sum(sum);
        if (lane == 0)
            warp_sum[warp] = sum;
        __syncthreads();
        if (warp == 0)
        {
            float tot = (lane < static_cast<int>(blockDim.x / 32)) ? warp_sum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0)
                inv_out = rsqrtf(tot / static_cast<float>(n) + eps);
        }
        __syncthreads();
        return inv_out;
    }

    __global__ void unit_rmsnorm_inplace_kernel(float *__restrict__ x, int n, float eps)
    {
        __shared__ float warp_sum[8];
        __shared__ float inv_out;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float sum = 0.0f;
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = x[i];
            sum = fmaf(v, v, sum);
        }
        const float inv = block_rmsnorm_inv(sum, n, eps, warp_sum, inv_out, lane, warp);
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
            x[i] *= inv;
    }

    __global__ void residual_postnorm_kernel(float *__restrict__ res,
                                             const float *__restrict__ branch,
                                             const float *__restrict__ post_w,
                                             int n, float eps)
    {
        __shared__ float warp_sum[8];
        __shared__ float inv_out;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float sum = 0.0f;
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = branch[i];
            sum = fmaf(v, v, sum);
        }
        const float inv = block_rmsnorm_inv(sum, n, eps, warp_sum, inv_out, lane, warp);
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
            res[i] += branch[i] * inv * post_w[i];
    }

    __global__ void residual_postnorm_add_kernel(float *__restrict__ res,
                                                 const float *__restrict__ branch_a,
                                                 const float *__restrict__ branch_b,
                                                 const float *__restrict__ post_w,
                                                 int n, float eps)
    {
        __shared__ float warp_sum[8];
        __shared__ float inv_out;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const bool has_b = branch_b != nullptr;
        float sum = 0.0f;
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = branch_a[i] + (has_b ? branch_b[i] : 0.0f);
            sum = fmaf(v, v, sum);
        }
        const float inv = block_rmsnorm_inv(sum, n, eps, warp_sum, inv_out, lane, warp);
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
        {
            const float v = branch_a[i] + (has_b ? branch_b[i] : 0.0f);
            res[i] += v * inv * post_w[i];
        }
    }

    __device__ __forceinline__ int8_t quantize_i8_dyn(float x, float inv)
    {
        int v = __float2int_rn(x * inv);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        return static_cast<int8_t>(v);
    }

    __global__ void qk_norm_rope_kv_kernel(float *__restrict__ q,
                                           float *__restrict__ k,
                                           const float *__restrict__ v,
                                           const float *__restrict__ q_norm,
                                           const float *__restrict__ k_norm,
                                           __half *__restrict__ cache_k,
                                           __half *__restrict__ cache_v,
                                           int pos_arg, const int32_t *pos_dev,
                                           int n_head, int n_kv, int head_dim,
                                           float eps, float rope_base, bool use_rope,
                                           int cache_cap)
    {
        const int pos = pos_dev ? *pos_dev : pos_arg;
        const int slot = (cache_cap > 0) ? (pos % cache_cap) : pos;
        const int h = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const int i0 = 2 * tid;
        const int i1 = 2 * tid + 1;
        const bool is_q = (h < n_head);
        const int head = is_q ? h : (h - n_head);
        const size_t off = static_cast<size_t>(head) * static_cast<size_t>(head_dim);
        float x0 = is_q ? q[off + i0] : k[off + i0];
        float x1 = is_q ? q[off + i1] : k[off + i1];
        float sq = x0 * x0 + x1 * x1;
        __shared__ float warp_sq[4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0)
            warp_sq[warp] = sq;
        __syncthreads();
        if (tid == 0)
        {
            float tot = 0.0f;
            const int nw = static_cast<int>(blockDim.x) >> 5;
            for (int w = 0; w < nw && w < 4; ++w)
                tot += warp_sq[w];
            warp_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv = warp_sq[0];
        const float *nw = is_q ? q_norm : k_norm;
        x0 = x0 * inv * nw[i0];
        x1 = x1 * inv * nw[i1];
        glimmer_dev::rope_apply_pair(x0, x1, tid, pos, head_dim, rope_base, use_rope);
        if (is_q)
        {
            q[off + i0] = x0;
            q[off + i1] = x1;
        }
        else
        {
            const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                                static_cast<size_t>(head)) *
                               static_cast<size_t>(head_dim);
            cache_k[dst + i0] = __float2half_rn(x0);
            cache_k[dst + i1] = __float2half_rn(x1);
            const float *vr = v + off;
            cache_v[dst + i0] = __float2half_rn(vr[i0]);
            cache_v[dst + i1] = __float2half_rn(vr[i1]);
        }
    }

    __global__ void gqa_attention_kernel(const float *__restrict__ q,
                                         const __half *__restrict__ cache_k,
                                         const __half *__restrict__ cache_v,
                                         float *__restrict__ out,
                                         int pos_arg, const int32_t *pos_dev,
                                         int n_head, int n_kv, int head_dim,
                                         int sw_win, float scale, int cache_cap)
    {
        const int pos = pos_dev ? *pos_dev : pos_arg;
        constexpr int kWarps = 4;
        const int h = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kv_h = h / (n_head / n_kv);
        const int dbase = 4 * lane;
        const float *qr = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim) + dbase;
        const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];
        const int end_p = pos + 1;
        const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
        float m = -INFINITY;
        float l = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int p = p0 + warp; p < end_p; p += kWarps)
        {
            const int slot = (cache_cap > 0) ? (p % cache_cap) : p;
            const size_t off = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                                static_cast<size_t>(kv_h)) *
                                   static_cast<size_t>(head_dim) +
                               dbase;
            const __half2 kh0 = *reinterpret_cast<const __half2 *>(cache_k + off);
            const __half2 kh1 = *reinterpret_cast<const __half2 *>(cache_k + off + 2);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);
            float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const __half2 vh0 = *reinterpret_cast<const __half2 *>(cache_v + off);
            const __half2 vh1 = *reinterpret_cast<const __half2 *>(cache_v + off + 2);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);
            glimmer_dev::attention_update_4(dot * scale, m, l, a0, a1, a2, a3, vf0.x, vf0.y,
                                             vf1.x, vf1.y);
        }
        glimmer_dev::attention_merge_4x128(
            warp, lane, tid, dbase, a0, a1, a2, a3, m, l,
            out + static_cast<size_t>(h) * static_cast<size_t>(head_dim));
    }

    __global__ void qk_norm_rope_kv_int8_kernel(float *__restrict__ q,
                                                float *__restrict__ k,
                                                const float *__restrict__ v,
                                                const float *__restrict__ q_norm,
                                                const float *__restrict__ k_norm,
                                                int8_t *__restrict__ cache_k,
                                                int8_t *__restrict__ cache_v,
                                                float *__restrict__ cache_k_scale,
                                                float *__restrict__ cache_v_scale,
                                                int pos_arg, const int32_t *pos_dev,
                                                int n_head, int n_kv, int head_dim,
                                                float eps, float rope_base, bool use_rope,
                                                int cache_cap)
    {
        const int pos = pos_dev ? *pos_dev : pos_arg;
        const int slot = (cache_cap > 0) ? (pos % cache_cap) : pos;
        const int h = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const int i0 = 2 * tid;
        const int i1 = 2 * tid + 1;
        const bool is_q = (h < n_head);
        const int head = is_q ? h : (h - n_head);
        const size_t off = static_cast<size_t>(head) * static_cast<size_t>(head_dim);
        float x0 = is_q ? q[off + i0] : k[off + i0];
        float x1 = is_q ? q[off + i1] : k[off + i1];
        float sq = x0 * x0 + x1 * x1;
        __shared__ float warp_sq[4];
        __shared__ float warp_kmax[4];
        __shared__ float warp_vmax[4];
        __shared__ float scale_inv[2];
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0)
            warp_sq[warp] = sq;
        __syncthreads();
        if (tid == 0)
        {
            float tot = 0.0f;
            const int nw = static_cast<int>(blockDim.x) >> 5;
            for (int w = 0; w < nw && w < 4; ++w)
                tot += warp_sq[w];
            warp_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv = warp_sq[0];
        const float *nw = is_q ? q_norm : k_norm;
        x0 = x0 * inv * nw[i0];
        x1 = x1 * inv * nw[i1];
        glimmer_dev::rope_apply_pair(x0, x1, tid, pos, head_dim, rope_base, use_rope);
        if (is_q)
        {
            q[off + i0] = x0;
            q[off + i1] = x1;
            return;
        }
        const float v0 = v[off + i0];
        const float v1 = v[off + i1];
        float kmax = fmaxf(fabsf(x0), fabsf(x1));
        float vmax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, o));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
        }
        if (lane == 0)
        {
            warp_kmax[warp] = kmax;
            warp_vmax[warp] = vmax;
        }
        __syncthreads();
        if (tid == 0)
        {
            float bkmax = 0.0f, bvmax = 0.0f;
            const int nwarp = static_cast<int>(blockDim.x) >> 5;
            for (int w = 0; w < nwarp && w < 4; ++w)
            {
                bkmax = fmaxf(bkmax, warp_kmax[w]);
                bvmax = fmaxf(bvmax, warp_vmax[w]);
            }
            const size_t si = static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                              static_cast<size_t>(head);
            cache_k_scale[si] = bkmax / 127.0f;
            cache_v_scale[si] = bvmax / 127.0f;
            scale_inv[0] = (bkmax > 0.0f) ? (127.0f / bkmax) : 0.0f;
            scale_inv[1] = (bvmax > 0.0f) ? (127.0f / bvmax) : 0.0f;
        }
        __syncthreads();
        const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                            static_cast<size_t>(head)) *
                           static_cast<size_t>(head_dim);
        cache_k[dst + i0] = quantize_i8_dyn(x0, scale_inv[0]);
        cache_k[dst + i1] = quantize_i8_dyn(x1, scale_inv[0]);
        cache_v[dst + i0] = quantize_i8_dyn(v0, scale_inv[1]);
        cache_v[dst + i1] = quantize_i8_dyn(v1, scale_inv[1]);
    }

    __global__ void gqa_attention_int8_kernel(const float *__restrict__ q,
                                              const int8_t *__restrict__ cache_k,
                                              const int8_t *__restrict__ cache_v,
                                              const float *__restrict__ scale_k,
                                              const float *__restrict__ scale_v,
                                              float *__restrict__ out,
                                              int pos_arg, const int32_t *pos_dev,
                                              int n_head, int n_kv, int head_dim,
                                              int sw_win, float scale, int cache_cap)
    {
        const int pos = pos_dev ? *pos_dev : pos_arg;
        constexpr int kWarps = 4;
        const int h = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kv_h = h / (n_head / n_kv);
        const int dbase = 4 * lane;
        const float *qr = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim) + dbase;
        const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];
        const int end_p = pos + 1;
        const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
        float m = -INFINITY;
        float l = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int p = p0 + warp; p < end_p; p += kWarps)
        {
            const int slot = (cache_cap > 0) ? (p % cache_cap) : p;
            const size_t off = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                                static_cast<size_t>(kv_h)) *
                                   static_cast<size_t>(head_dim) +
                               dbase;
            const size_t si = static_cast<size_t>(slot) * static_cast<size_t>(n_kv) +
                              static_cast<size_t>(kv_h);
            const float sk = scale_k[si];
            const float sv = scale_v[si];
            float dot = q0 * (static_cast<float>(cache_k[off + 0]) * sk) +
                        q1 * (static_cast<float>(cache_k[off + 1]) * sk) +
                        q2 * (static_cast<float>(cache_k[off + 2]) * sk) +
                        q3 * (static_cast<float>(cache_k[off + 3]) * sk);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float vf0 = static_cast<float>(cache_v[off + 0]) * sv;
            const float vf1 = static_cast<float>(cache_v[off + 1]) * sv;
            const float vf2 = static_cast<float>(cache_v[off + 2]) * sv;
            const float vf3 = static_cast<float>(cache_v[off + 3]) * sv;
            glimmer_dev::attention_update_4(dot * scale, m, l, a0, a1, a2, a3, vf0, vf1, vf2,
                                             vf3);
        }
        glimmer_dev::attention_merge_4x128(
            warp, lane, tid, dbase, a0, a1, a2, a3, m, l,
            out + static_cast<size_t>(h) * static_cast<size_t>(head_dim));
    }

    __global__ void add_inplace_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                       int n)
    {
        const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
        if (i < n)
            dst[i] += src[i];
    }
} // namespace

void f16_to_f32(const void *x_half, float *y, int n, cudaStream_t stream)
{
    if (n <= 0)
        return;
    const int blocks = (n + 255) / 256;
    f16_to_f32_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __half *>(x_half), y, n);
    check_cuda(cudaGetLastError(), "f16_to_f32");
}

void q4k_dequant_tile(const uint8_t *src, int src_row0, void *dst_half,
                      int k, int rows, cudaStream_t stream)
{
    if (rows <= 0 || k <= 0)
        return;
    q4k_dequant_tile_kernel<<<rows, 256, 0, stream>>>(
        src, static_cast<__half *>(dst_half), src_row0, nullptr, k, rows);
    check_cuda(cudaGetLastError(), "q4k_dequant_tile");
}

void q4k_dequant_tile_dyn(const uint8_t *src, const int32_t *src_row0_dev, void *dst_half,
                          int k, int rows, cudaStream_t stream)
{
    if (rows <= 0 || k <= 0)
        return;
    q4k_dequant_tile_kernel<<<rows, 256, 0, stream>>>(
        src, static_cast<__half *>(dst_half), 0, src_row0_dev, k, rows);
    check_cuda(cudaGetLastError(), "q4k_dequant_tile_dyn");
}

void unit_rmsnorm_inplace(float *x, int n, float eps, cudaStream_t stream)
{
    unit_rmsnorm_inplace_kernel<<<1, 256, 0, stream>>>(x, n, eps);
    check_cuda(cudaGetLastError(), "unit_rmsnorm_inplace");
}

void residual_postnorm(float *res, const float *branch, const float *post_w,
                       int n, float eps, cudaStream_t stream)
{
    residual_postnorm_kernel<<<1, 256, 0, stream>>>(res, branch, post_w, n, eps);
    check_cuda(cudaGetLastError(), "residual_postnorm");
}

void residual_postnorm_add(float *res, const float *branch_a, const float *branch_b,
                           const float *post_w, int n, float eps, cudaStream_t stream)
{
    if (n <= 0)
        return;
    if (res == nullptr || branch_a == nullptr || post_w == nullptr)
        throw std::invalid_argument("residual_postnorm_add: null pointer");
    residual_postnorm_add_kernel<<<1, 256, 0, stream>>>(res, branch_a, branch_b, post_w, n,
                                                        eps);
    check_cuda(cudaGetLastError(), "residual_postnorm_add");
}

void add_inplace(float *dst, const float *src, int n, cudaStream_t stream)
{
    if (n <= 0)
        return;
    if (dst == nullptr || src == nullptr)
        throw std::invalid_argument("add_inplace: null pointer");
    const int blocks = (n + 255) / 256;
    add_inplace_kernel<<<blocks, 256, 0, stream>>>(dst, src, n);
    check_cuda(cudaGetLastError(), "add_inplace");
}

void qk_norm_rope_kv_dyn(float *q, float *k, const float *v,
                         const float *q_norm, const float *k_norm,
                         void *cache_k_half, void *cache_v_half,
                         const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                         float eps, float rope_base, bool use_rope, cudaStream_t stream,
                         int cache_cap)
{
    if (cache_cap < 0)
        throw std::invalid_argument("qk_norm_rope_kv_dyn: cache_cap must be non-negative");
    const unsigned grid = static_cast<unsigned>(n_head + n_kv);
    const unsigned block = static_cast<unsigned>(head_dim / 2);
    qk_norm_rope_kv_kernel<<<grid, block, 0, stream>>>(
        q, k, v, q_norm, k_norm, static_cast<__half *>(cache_k_half),
        static_cast<__half *>(cache_v_half), 0, pos_dev, n_head, n_kv, head_dim,
        eps, rope_base, use_rope, cache_cap);
    check_cuda(cudaGetLastError(), "qk_norm_rope_kv_dyn");
}

void gqa_attention_dyn(const float *q, const void *cache_k_half, const void *cache_v_half,
                       float *out, const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                       int sliding_window, float scale, cudaStream_t stream, int cache_cap)
{
    if (cache_cap < 0)
        throw std::invalid_argument("gqa_attention_dyn: cache_cap must be non-negative");
    if (head_dim != 128)
        throw std::invalid_argument("gqa_attention_dyn requires head_dim=128");
    gqa_attention_kernel<<<n_head, 128, 0, stream>>>(
        q, static_cast<const __half *>(cache_k_half),
        static_cast<const __half *>(cache_v_half), out, 0, pos_dev, n_head, n_kv,
        head_dim, sliding_window, scale, cache_cap);
    check_cuda(cudaGetLastError(), "gqa_attention_dyn");
}

void qk_norm_rope_kv_int8_dyn(float *q, float *k, const float *v,
                              const float *q_norm, const float *k_norm,
                              int8_t *cache_k, int8_t *cache_v,
                              float *cache_k_scale, float *cache_v_scale,
                              const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                              float eps, float rope_base, bool use_rope,
                              cudaStream_t stream, int cache_cap)
{
    if (cache_cap < 0)
        throw std::invalid_argument(
            "qk_norm_rope_kv_int8_dyn: cache_cap must be non-negative");
    if (head_dim != 128)
        throw std::invalid_argument(
            "qk_norm_rope_kv_int8_dyn requires head_dim=128");
    if (q == nullptr || k == nullptr || v == nullptr || q_norm == nullptr ||
        k_norm == nullptr || cache_k == nullptr || cache_v == nullptr ||
        cache_k_scale == nullptr || cache_v_scale == nullptr)
        throw std::invalid_argument("qk_norm_rope_kv_int8_dyn: null pointer");
    const unsigned grid = static_cast<unsigned>(n_head + n_kv);
    const unsigned block = static_cast<unsigned>(head_dim / 2);
    qk_norm_rope_kv_int8_kernel<<<grid, block, 0, stream>>>(
        q, k, v, q_norm, k_norm, cache_k, cache_v, cache_k_scale, cache_v_scale,
        0, pos_dev, n_head, n_kv, head_dim, eps, rope_base, use_rope, cache_cap);
    check_cuda(cudaGetLastError(), "qk_norm_rope_kv_int8_dyn");
}

void gqa_attention_int8_dyn(const float *q, const int8_t *cache_k,
                            const int8_t *cache_v, const float *cache_k_scale,
                            const float *cache_v_scale, float *out,
                            const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                            int sliding_window, float scale, cudaStream_t stream,
                            int cache_cap)
{
    if (cache_cap < 0)
        throw std::invalid_argument(
            "gqa_attention_int8_dyn: cache_cap must be non-negative");
    if (head_dim != 128)
        throw std::invalid_argument("gqa_attention_int8_dyn requires head_dim=128");
    if (q == nullptr || cache_k == nullptr || cache_v == nullptr ||
        cache_k_scale == nullptr || cache_v_scale == nullptr || out == nullptr)
        throw std::invalid_argument("gqa_attention_int8_dyn: null pointer");
    gqa_attention_int8_kernel<<<n_head, 128, 0, stream>>>(
        q, cache_k, cache_v, cache_k_scale, cache_v_scale, out, 0, pos_dev,
        n_head, n_kv, head_dim, sliding_window, scale, cache_cap);
    check_cuda(cudaGetLastError(), "gqa_attention_int8_dyn");
}

} // namespace glimmer_kernels
