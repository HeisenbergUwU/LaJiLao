// 优化版模型融合算子与量化内核（FP32/FP16，sm_75，无 sm_80+ 指令）。
// Fused operations and quantized kernels for the optimized model (FP32/FP16,
// sm_75; no sm_80+ instructions).
#include "glimmer_internal.hpp"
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
                            unsigned long long seed, int32_t *__restrict__ out_idx)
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
        const float cutoff = lo;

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

void sample_token_gpu(const float *logits, int n, float temperature, float top_p,
                      uint64_t seed, int32_t *out_idx, cudaStream_t stream)
{
    check_args(n > 0, "sample_token_gpu", "n must be positive", n);
    check_args(logits != nullptr && out_idx != nullptr, "sample_token_gpu",
               "logits and out_idx must be non-null", n);
    check_args(std::isfinite(temperature) && temperature > 0.0f, "sample_token_gpu",
               "temperature must be finite and > 0", n);
    check_args(std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f, "sample_token_gpu",
               "top_p must be in (0, 1]", n);
    sample_token_kernel<<<1, kLargeThreads, 0, stream>>>(logits, n, 1.0f / temperature, top_p,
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
// Standalone fused Q4_K x Q8_1 DP4A GEMV for sm_75 (Turing).
//
// Only sm_75-safe primitives are used: __dp4a, __shfl_* , __ldg, fp16
// conversion intrinsics. No sm_80+ instructions (no BF16 math, TF32, FP8,
// cp.async, TMA, wgmma, __reduce_add_sync).



namespace q4k_dp4a
{
    namespace
    {

        [[noreturn]] void throw_cuda_error(cudaError_t err, const char *expr, const char *op,
                                           int device, std::size_t bytes, const char *file,
                                           int line)
        {
            std::ostringstream msg;
            msg << "CUDA error in " << op << ": " << expr << " failed: device=" << device
                << " size=" << bytes << " code=" << static_cast<int>(err) << " ("
                << cudaGetErrorString(err) << ") at " << file << ":" << line;
            throw CudaError(msg.str());
        }

#define Q4K_CUDA_CHECK(expr, op, device, bytes)                                                                 \
    do                                                                                                          \
    {                                                                                                           \
        const cudaError_t q4k_err_ = (expr);                                                                    \
        if (q4k_err_ != cudaSuccess)                                                                            \
            throw_cuda_error(q4k_err_, #expr, (op), (device), (bytes), __FILE__, __LINE__);                     \
    } while (0)

        // Sets `device` for the duration of an API call and restores the caller's
        // previous device on exit. Functions take an explicit device_id; they
        // never depend on implicit current-device state.
        class DeviceGuard
        {
        public:
            DeviceGuard(int device, const char *op, std::size_t bytes)
                : device_(device), previous_(-1), changed_(false)
            {
                int prev = -1;
                Q4K_CUDA_CHECK(cudaGetDevice(&prev), op, device_, bytes);
                previous_ = prev;
                if (prev != device_)
                {
                    Q4K_CUDA_CHECK(cudaSetDevice(device_), op, device_, bytes);
                    changed_ = true;
                }
            }

            ~DeviceGuard() noexcept
            {
                if (changed_)
                {
                    // Best-effort restore; destructors cannot throw.
                    (void)cudaSetDevice(previous_);
                }
            }

            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;

        private:
            int device_;
            int previous_;
            bool changed_;
        };

        // 36-byte Q8_1 block, 4-byte aligned. `ds.x` = d, `ds.y` = s (Strata
        // convention: clamped sum of input floats; see header documentation).
        struct __align__(4) Q81Block
        {
            __half2 ds;
            int8_t qs[32];
        };
        static_assert(sizeof(Q81Block) == kQ81BlockBytes, "Q8_1 block must be 36 bytes");
        static_assert(alignof(Q81Block) == kQ81BlockAlignment, "Q8_1 block must be 4-byte aligned");

        // -----------------------------------------------------------------
        // Activation quantizer: FP32 -> Q8_1 (one warp = one 32-element block)
        // -----------------------------------------------------------------
        __global__ void __launch_bounds__(256, 4)
            quantize_f32_to_q8_1_kernel(const float *__restrict__ x,
                                        Q81Block *__restrict__ out, int n_total)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int blk_idx = static_cast<int>(blockIdx.x) * 8 + warp;
            const int base = blk_idx * 32;
            if (base >= n_total)
                return; // uniform across the warp

            const float v = __ldg(x + base + lane);
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }

            float d = 0.0f;
            float inv_d = 0.0f;
            if (lane == 0)
            {
                d = __fdiv_rn(amax, 127.0f);
                if (fabsf(d) > 65504.0f)
                    d = copysignf(65504.0f, d);
                inv_d = (amax != 0.0f && d != 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;
            }
            inv_d = __shfl_sync(0xffffffffu, inv_d, 0);

            int8_t q = 0;
            if (amax != 0.0f)
            {
                float qf = roundf(v * inv_d);
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                q = static_cast<int8_t>(qf);
            }

            Q81Block *dst = out + blk_idx;
            dst->qs[lane] = q;
            if (lane == 0)
            {
                float s = sum;
                if (s > 65504.0f)
                    s = 65504.0f;
                else if (s < -65504.0f)
                    s = -65504.0f;
                dst->ds = __halves2half2(__float2half(d), __float2half(s));
            }
#else
            (void)x;
            (void)out;
            (void)n_total;
#endif
        }

        // -----------------------------------------------------------------
        // Fused Q4_K x Q8_1 DP4A GEMV
        //
        // 128 threads / block = 16 rows / block, 8 lanes per row.
        // Each 8-lane group covers one 256-weight Q4_K super-block per K-loop
        // iteration: lane sb (0..7) owns one 32-weight sub-block. The lane
        // with lane&24 == lane loads the 16-byte Q4_K header (d, dmin, packed
        // scales); each lane loads a 16-byte vector of the 128-byte qs area
        // and the 8 lanes exchange nibble planes via warp shuffles.
        // Activation Q8_1 chunks (288 bytes = 72 ints) are staged in shared
        // memory double-buffered so one __syncthreads() per K-chunk protects
        // both the current write and the previous slot's readers.
        // -----------------------------------------------------------------
        template <int Tokens>
        __global__ void __launch_bounds__(128, 4)
            gemv_q4k_q8_1_kernel(const uint4 *__restrict__ weights,
                                 const int *__restrict__ xq,
                                 float *__restrict__ y,
                                 int chunks, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72; // 8 Q8_1 blocks * 9 words (36 B)
            constexpr int kRowsPerBlock = 16;
            constexpr unsigned kFullMask = 0xffffffffu;

            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;      // sub-block within the 256-weight chunk
            const int first = lane & 24;  // first lane of this 8-lane row group
            const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid >> 3);
            const bool valid = row < N;
            const uint4 *w = weights +
                             static_cast<std::size_t>(valid ? row : 0) *
                                 static_cast<std::size_t>(chunks) * 9u;

            __shared__ int tile[2][Tokens][kWordsPerChunk];
            float sums[Tokens];
#pragma unroll
            for (int j = 0; j < Tokens; ++j)
                sums[j] = 0.0f;

            constexpr int kLoaders = 128 / Tokens;
            const int t_loader = tid / kLoaders;
            const int loader_lane = tid % kLoaders;

#pragma unroll 1
            for (int k = 0; k < chunks; ++k)
            {
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (valid && lane == first)
                    header = __ldg(w);
                if (valid)
                    packed = __ldg(w + 1 + sb);
                w += 9;

                const int slot = k & 1;
                const std::size_t base =
                    (static_cast<std::size_t>(t_loader) * static_cast<std::size_t>(chunks) +
                     static_cast<std::size_t>(k)) *
                    kWordsPerChunk;
#pragma unroll
                for (int offset = 0; offset < kWordsPerChunk; offset += kLoaders)
                {
                    const int i = offset + loader_lane;
                    if (i < kWordsPerChunk)
                        tile[slot][t_loader][i] =
                            (t_loader < T) ? __ldg(xq + base + i) : 0;
                }

                const unsigned dm = __shfl_sync(kFullMask, header.x, first);
                const int shift = 8 * (sb & 3);
                const unsigned a = __shfl_sync(kFullMask, header.y, first) >> shift;
                const unsigned b = __shfl_sync(kFullMask, header.z, first) >> shift;
                const unsigned c = __shfl_sync(kFullMask, header.w, first) >> shift;
                const unsigned sc =
                    (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn =
                    (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(dm & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(dm >> 16)));
                const float scale = d_w * static_cast<float>(sc);
                const float bias = -dmin * static_cast<float>(mn);

                const int src = first + (sb & 6);
                const int plane = 4 * (sb & 1);
                const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
                int q[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    q[i] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src) >> plane) & 0x0f0f0f0fu);
                    q[i + 4] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src + 1) >> plane) & 0x0f0f0f0fu);
                }
                __syncthreads();

#pragma unroll
                for (int j = 0; j < Tokens; ++j)
                {
                    const int *act = &tile[slot][j][sb * 9];
                    const unsigned ds = static_cast<unsigned>(act[0]);
                    const float d8 = __half2float(__ushort_as_half(
                        static_cast<unsigned short>(ds & 0xffffu)));
                    int dot = 0;
                    int dot_sum = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const int a_val = act[i + 1];
                        dot = __dp4a(q[i], a_val, dot);
                        dot_sum = __dp4a(0x01010101, a_val, dot_sum);
                    }
                    const float s8 = d8 * static_cast<float>(dot_sum);
                    sums[j] = fmaf(scale * d8, static_cast<float>(dot),
                                   fmaf(bias, s8, sums[j]));
                }
            }

#pragma unroll
            for (int j = 0; j < Tokens; ++j)
            {
                float sum = sums[j];
#pragma unroll
                for (int delta = 4; delta; delta >>= 1)
                    sum += __shfl_down_sync(kFullMask, sum, delta, 8);
                if (sb == 0 && valid && j < T)
                    y[static_cast<std::size_t>(j) * static_cast<std::size_t>(N) +
                      static_cast<std::size_t>(row)] = sum;
            }
#else
            (void)weights;
            (void)xq;
            (void)y;
            (void)chunks;
            (void)N;
            (void)T;
#endif
        }

        template <int Tokens>
        void launch_gemv_kernel(const uint4 *weights, const int *xq, float *y,
                                int chunks, int N, int T, cudaStream_t stream)
        {
            const unsigned grid = static_cast<unsigned>((N + 15) / 16);
            gemv_q4k_q8_1_kernel<Tokens><<<grid, 128, 0, stream>>>(
                weights, xq, y, chunks, N, T);
        }

        struct GemvT1MultiArgs
        {
            const uint4 *w[4];
            float *y[4];
            int n[4];
            int block_start[5];
            int nseg;
            int chunks;
        };

        __global__ void __launch_bounds__(128, 4)
            gemv_q4k_q8_1_multi_t1_kernel(
                const uint4 *__restrict__ w0, float *__restrict__ y0, int n0,
                const uint4 *__restrict__ w1, float *__restrict__ y1, int n1,
                const uint4 *__restrict__ w2, float *__restrict__ y2, int n2,
                const uint4 *__restrict__ w3, float *__restrict__ y3, int n3,
                int chunks, int b1, int b2, int b3, int nseg,
                const int *__restrict__ xq)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kWordsPerChunk = 72;
            constexpr int kRowsPerBlock = 16;
            constexpr unsigned kFullMask = 0xffffffffu;
            const int bid = static_cast<int>(blockIdx.x);
            const uint4 *wbase;
            float *y;
            int N;
            int local_block;
            if (nseg <= 1 || bid < b1)
            {
                wbase = w0;
                y = y0;
                N = n0;
                local_block = bid;
            }
            else if (nseg <= 2 || bid < b2)
            {
                wbase = w1;
                y = y1;
                N = n1;
                local_block = bid - b1;
            }
            else if (bid < b3)
            {
                wbase = w2;
                y = y2;
                N = n2;
                local_block = bid - b2;
            }
            else
            {
                wbase = w3;
                y = y3;
                N = n3;
                local_block = bid - b3;
            }
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int sb = lane & 7;
            const int first = lane & 24;
            const int row = local_block * kRowsPerBlock + (tid >> 3);
            const bool valid = row < N;
            const uint4 *w = wbase +
                             static_cast<std::size_t>(valid ? row : 0) *
                                 static_cast<std::size_t>(chunks) * 9u;

            __shared__ int tile[2][kWordsPerChunk];
            float sum = 0.0f;
            const int loader_lane = tid;
            // 128 threads cooperatively stage 72 activation words per K chunk.
            for (int k = 0; k < chunks; ++k)
            {
                uint4 header = make_uint4(0u, 0u, 0u, 0u);
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (valid && lane == first)
                    header = __ldg(w);
                if (valid)
                    packed = __ldg(w + 1 + sb);
                w += 9;

                const int slot = k & 1;
                const int *src = xq + static_cast<std::size_t>(k) * kWordsPerChunk;
                if (loader_lane < kWordsPerChunk)
                    tile[slot][loader_lane] = __ldg(src + loader_lane);

                const unsigned dm = __shfl_sync(kFullMask, header.x, first);
                const int shift = 8 * (sb & 3);
                const unsigned a = __shfl_sync(kFullMask, header.y, first) >> shift;
                const unsigned b = __shfl_sync(kFullMask, header.z, first) >> shift;
                const unsigned c = __shfl_sync(kFullMask, header.w, first) >> shift;
                const unsigned sc =
                    (sb < 4) ? (a & 63u) : ((c & 15u) | ((a & 192u) >> 2));
                const unsigned mn =
                    (sb < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b & 192u) >> 2));
                const float d_w = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(dm & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(dm >> 16)));
                const float scale = d_w * static_cast<float>(sc);
                const float bias = -dmin * static_cast<float>(mn);

                const int src_lane = first + (sb & 6);
                const int plane = 4 * (sb & 1);
                const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
                int q[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    q[i] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src_lane) >> plane) & 0x0f0f0f0fu);
                    q[i + 4] = static_cast<int>(
                        (__shfl_sync(kFullMask, data[i], src_lane + 1) >> plane) & 0x0f0f0f0fu);
                }
                __syncthreads();

                const int *act = &tile[slot][sb * 9];
                const unsigned ds = static_cast<unsigned>(act[0]);
                const float d8 = __half2float(__ushort_as_half(
                    static_cast<unsigned short>(ds & 0xffffu)));
                int dot = 0;
                int dot_sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int a_val = act[i + 1];
                    dot = __dp4a(q[i], a_val, dot);
                    dot_sum = __dp4a(0x01010101, a_val, dot_sum);
                }
                const float s8 = d8 * static_cast<float>(dot_sum);
                sum = fmaf(scale * d8, static_cast<float>(dot),
                           fmaf(bias, s8, sum));
            }

#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                sum += __shfl_down_sync(kFullMask, sum, delta, 8);
            if (sb == 0 && valid)
                y[static_cast<std::size_t>(row)] = sum;
#else
            (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
            (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
            (void)chunks; (void)b1; (void)b2; (void)b3; (void)nseg; (void)xq;
#endif
        }

    } // namespace

    void quantize_f32_to_q8_1(const float *x_f32, void *out_q8_1, std::int64_t n,
                              int device_id, cudaStream_t stream)
    {
        if (x_f32 == nullptr)
            throw std::invalid_argument("quantize_f32_to_q8_1: x_f32 is null");
        if (out_q8_1 == nullptr)
            throw std::invalid_argument("quantize_f32_to_q8_1: out_q8_1 is null");
        if (n <= 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: n must be positive (got n=" +
                                        std::to_string(n) + ")");
        if ((n % 32) != 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: n must be a multiple of 32 (got n=" +
                                        std::to_string(n) + ")");
        if (n > static_cast<std::int64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("quantize_f32_to_q8_1: n exceeds int range");
        if ((reinterpret_cast<std::uintptr_t>(x_f32) & 3u) != 0)
            throw std::invalid_argument("quantize_f32_to_q8_1: x_f32 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(out_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument(
                "quantize_f32_to_q8_1: out_q8_1 must be 4-byte aligned");

        const std::size_t n_blocks = static_cast<std::size_t>(n / 32);
        const std::size_t out_bytes = n_blocks * kQ81BlockBytes;
        const std::size_t in_bytes = static_cast<std::size_t>(n) * sizeof(float);

        DeviceGuard guard(device_id, "quantize_f32_to_q8_1", in_bytes);
        const unsigned grid = static_cast<unsigned>((n_blocks + 7) / 8);
        quantize_f32_to_q8_1_kernel<<<grid, 256, 0, stream>>>(
            x_f32, static_cast<Q81Block *>(out_q8_1), static_cast<int>(n));
        Q4K_CUDA_CHECK(cudaGetLastError(),
                       "quantize_f32_to_q8_1 kernel launch", device_id,
                       std::max(in_bytes, out_bytes));
    }

    void gemv_q4k_q8_1(const void *weights, const void *x_q8_1, float *y_f32,
                       int K, int N, int T, int device_id, cudaStream_t stream)
    {
        if (weights == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: weights is null");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: x_q8_1 is null");
        if (y_f32 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1: y_f32 is null");
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: K must be a positive multiple of 256 (got K=" +
                std::to_string(K) + ")");
        if (N <= 0)
            throw std::invalid_argument("gemv_q4k_q8_1: N must be positive (got N=" +
                                        std::to_string(N) + ")");
        if (T < 1 || T > kMaxSmallT)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: T must be in [1, 16] (got T=" + std::to_string(T) + ")");
        if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1: weights must be 16-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument("gemv_q4k_q8_1: x_q8_1 must be 4-byte aligned");
        if ((reinterpret_cast<std::uintptr_t>(y_f32) & 3u) != 0)
            throw std::invalid_argument("gemv_q4k_q8_1: y_f32 must be 4-byte aligned");

        const int chunks = K / kQ4KBlockWeights;
        const std::size_t weight_bytes =
            static_cast<std::size_t>(N) * static_cast<std::size_t>(chunks) * kQ4KBlockBytes;
        const std::size_t act_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(K / kQ81BlockWeights) *
            kQ81BlockBytes;
        const std::size_t out_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * sizeof(float);

        const std::string launch_op =
            "gemv_q4k_q8_1 kernel launch [K=" + std::to_string(K) + " N=" +
            std::to_string(N) + " T=" + std::to_string(T) + "]";

        DeviceGuard guard(device_id, "gemv_q4k_q8_1", weight_bytes);
        const auto *w = static_cast<const uint4 *>(weights);
        const auto *xq = static_cast<const int *>(x_q8_1);
        if (T <= 1)
            launch_gemv_kernel<1>(w, xq, y_f32, chunks, N, T, stream);
        else if (T <= 4)
            launch_gemv_kernel<4>(w, xq, y_f32, chunks, N, T, stream);
        else if (T <= 8)
            launch_gemv_kernel<8>(w, xq, y_f32, chunks, N, T, stream);
        else
            launch_gemv_kernel<16>(w, xq, y_f32, chunks, N, T, stream);
        Q4K_CUDA_CHECK(cudaGetLastError(), launch_op.c_str(), device_id,
                       std::max(weight_bytes, std::max(act_bytes, out_bytes)));
    }

    void gemv_q4k_q8_1_multi_t1(const GemvT1Segment *segments, int num_segments,
                                const void *x_q8_1, int device_id, cudaStream_t stream)
    {
        if (segments == nullptr || num_segments <= 0 || num_segments > 4)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: num_segments must be in [1,4]");
        if (x_q8_1 == nullptr)
            throw std::invalid_argument("gemv_q4k_q8_1_multi_t1: x_q8_1 is null");
        if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & (kQ81BlockAlignment - 1)) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: x_q8_1 must be 4-byte aligned");
        const int K = segments[0].K;
        if (K <= 0 || (K % kQ4KBlockWeights) != 0)
            throw std::invalid_argument(
                "gemv_q4k_q8_1_multi_t1: K must be a positive multiple of 256");
        const int chunks = K / kQ4KBlockWeights;
        GemvT1MultiArgs args{};
        args.nseg = num_segments;
        args.chunks = chunks;
        args.block_start[0] = 0;
        std::size_t total_weight_bytes = 0;
        for (int i = 0; i < num_segments; ++i)
        {
            const auto &s = segments[i];
            if (s.K != K)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: all segments must have the same K");
            if (s.weights == nullptr || s.y == nullptr)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: weights/y is null");
            if (s.N <= 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: N must be positive");
            if ((reinterpret_cast<std::uintptr_t>(s.weights) & 15u) != 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: weights must be 16-byte aligned");
            if ((reinterpret_cast<std::uintptr_t>(s.y) & 3u) != 0)
                throw std::invalid_argument(
                    "gemv_q4k_q8_1_multi_t1: y must be 4-byte aligned");
            args.w[i] = static_cast<const uint4 *>(s.weights);
            args.y[i] = s.y;
            args.n[i] = s.N;
            args.block_start[i + 1] = args.block_start[i] + (s.N + 15) / 16;
            total_weight_bytes += static_cast<std::size_t>(s.N) * chunks *
                                  kQ4KBlockBytes;
        }
        const std::size_t act_bytes =
            static_cast<std::size_t>(K / kQ81BlockWeights) * kQ81BlockBytes;
        DeviceGuard guard(device_id, "gemv_q4k_q8_1_multi_t1", total_weight_bytes);
        gemv_q4k_q8_1_multi_t1_kernel<<<args.block_start[num_segments], 128, 0, stream>>>(
            args.w[0], args.y[0], args.n[0], args.w[1], args.y[1], args.n[1],
            args.w[2], args.y[2], args.n[2], args.w[3], args.y[3], args.n[3],
            chunks, args.block_start[1], args.block_start[2], args.block_start[3],
            num_segments, static_cast<const int *>(x_q8_1));
        Q4K_CUDA_CHECK(cudaGetLastError(), "gemv_q4k_q8_1_multi_t1 launch", device_id,
                       std::max(total_weight_bytes, act_bytes));
    }

} // namespace q4k_dp4a
// sm_75 CUDA kernels for Q6_K dequantization and fused Q6_K x Q8_1 DP4A GEMV.
// No sm_80+ features are used: only byte loads, __half conversion, __dp4a and
// warp shuffles, compiled fixed for -DCMAKE_CUDA_ARCHITECTURES=75.



namespace q6k
{
namespace
{

[[noreturn]] void throw_cuda_error(cudaError_t err, const char *expr, int device_id,
                                   const char *context, std::size_t bytes, int k, int n)
{
    std::ostringstream msg;
    msg << "LAJILAO CUDA error: " << cudaGetErrorString(err) << " (code="
        << static_cast<int>(err) << "), device=" << device_id << ", op=" << expr
        << ", context=" << context << ", bytes=" << bytes << ", k=" << k << ", n=" << n;
    throw std::runtime_error(msg.str());
}

#define LAJILAO_CUDA_CHECK(expr, device_id, context, bytes, k, n)                 \
    do                                                                            \
    {                                                                             \
        const cudaError_t _lajilao_err = (expr);                                  \
        if (_lajilao_err != cudaSuccess)                                          \
            throw_cuda_error(_lajilao_err, #expr, (device_id), (context),         \
                             (bytes), (k), (n));                                  \
    } while (0)

void prepare_device(int device_id, int k, int n, std::size_t bytes, const char *context)
{
    if (device_id < 0)
        throw std::invalid_argument("Q6_K CUDA: device_id must be non-negative");
    int count = 0;
    LAJILAO_CUDA_CHECK(cudaGetDeviceCount(&count), device_id, context, bytes, k, n);
    if (device_id >= count)
        throw std::invalid_argument("Q6_K CUDA: device_id out of range");
    LAJILAO_CUDA_CHECK(cudaSetDevice(device_id), device_id, context, bytes, k, n);
    int major = 0;
    int minor = 0;
    LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id),
                       device_id, context, bytes, k, n);
    LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id),
                       device_id, context, bytes, k, n);
    if (major != 7 || minor != 5)
    {
        std::ostringstream msg;
        msg << "Q6_K CUDA kernels require sm_75 (compute capability 7.5); device=" << device_id
            << " has " << major << "." << minor << ", k=" << k << ", n=" << n
            << ", bytes=" << bytes << ", context=" << context;
        throw std::runtime_error(msg.str());
    }
}

using glimmer_dev::half_bits_to_float;
using glimmer_dev::warp_reduce_sum_down;

// Q6_K blocks are 210 bytes (2-byte aligned), so ql/qh word addresses are
// always 2-byte aligned but may be 2 mod 4. Use two legal 16-bit loads.
__device__ __forceinline__ int load_u32_even(const uint8_t *p)
{
    const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}



// Multi-token variant: one warp per output row, loads each Q6_K weight block
// once and reuses it across up to 16 activation rows.
template <int Tokens>
__global__ void gemv_q6k_q8_1_rows_kernel(const uint8_t *__restrict__ w,
                                          const Q8_1Block *__restrict__ xq8,
                                          float *__restrict__ y,
                                          int n, int nb, int T)
{
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                             static_cast<int>(threadIdx.x)) >> 5;
    if (warp_global >= n)
        return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lane_grp = lane >> 3;
    const int seg = lane & 7;
    const int h = seg >> 2;
    const int t = seg & 3;
    const int ql_seg_off = h * 64 + ((t & 1) ? 32 : 0);
    const int qh_seg_off = 128 + h * 32;
    const int nib_shift = (t >= 2) ? 4 : 0;
    const int hi_shift = 2 * t;
    const uint8_t *row = w + static_cast<std::size_t>(warp_global) *
                                 static_cast<std::size_t>(nb) * Q6K_BLOCK_BYTES;
    const int sub32 = static_cast<int>(0xE0E0E0E0u);
    const std::size_t token_stride = static_cast<std::size_t>(nb) * 8u;

    float acc[Tokens];
#pragma unroll
    for (int ti = 0; ti < Tokens; ++ti)
        acc[ti] = 0.0f;

    for (int kb = lane_grp; kb < nb; kb += 4)
    {
        const uint8_t *blk = row + static_cast<std::size_t>(kb) * Q6K_BLOCK_BYTES;
        const float d = half_bits_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
        const int sc0 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t]));
        const int sc1 = static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t + 1]));
        int packed[8];
#pragma unroll
        for (int wi = 0; wi < 8; ++wi)
        {
            const int qlw = load_u32_even(blk + ql_seg_off + wi * 4);
            const int qhw = load_u32_even(blk + qh_seg_off + wi * 4);
            packed[wi] = ((qlw >> nib_shift) & 0x0F0F0F0F) |
                         (((qhw >> hi_shift) & 0x03030303) << 4);
        }
        const Q8_1Block *qbase = xq8 + static_cast<std::size_t>(kb) * 8 + seg;
#pragma unroll
        for (int ti = 0; ti < Tokens; ++ti)
        {
            const int token = ti;
            const Q8_1Block *q8 = qbase + static_cast<std::size_t>(token) * token_stride;
            const float d8 = half_bits_to_float(q8->d);
            const uint8_t *qs8 = reinterpret_cast<const uint8_t *>(q8->qs);
            int sumi0 = 0;
            int sumi1 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi0 = __dp4a(packed[wi], u, sumi0);
                sumi0 = __dp4a(sub32, u, sumi0);
            }
#pragma unroll
            for (int wi = 4; wi < 8; ++wi)
            {
                const int u = reinterpret_cast<const int *>(qs8)[wi];
                sumi1 = __dp4a(packed[wi], u, sumi1);
                sumi1 = __dp4a(sub32, u, sumi1);
            }
            const float combined = static_cast<float>(sc0) * static_cast<float>(sumi0) +
                                   static_cast<float>(sc1) * static_cast<float>(sumi1);
            if (token < T)
                acc[ti] += d * d8 * combined;
        }
    }
#pragma unroll
    for (int ti = 0; ti < Tokens; ++ti)
    {
        const float sum = warp_reduce_sum_down(acc[ti]);
        if (lane == 0 && ti < T)
            y[static_cast<std::size_t>(ti) * static_cast<std::size_t>(n) +
              static_cast<std::size_t>(warp_global)] = sum;
    }
}

constexpr int kWarpsPerBlock = 8;
constexpr int kPackedBlockBytes = 288;
constexpr int kPackedBlockU4 = kPackedBlockBytes / 16;

__device__ __forceinline__ int q6k_decode_signed_elem(const uint8_t *blk, int e)
{
    const int h = e >> 7;
    const int rem = e & 127;
    const int t = rem >> 5;
    const int l = rem & 31;
    const int ql_off = h * 64 + ((t & 1) ? 32 : 0) + l;
    const int qh_off = 128 + h * 32 + l;
    const int nib_shift = (t >= 2) ? 4 : 0;
    const int q = (static_cast<int>((blk[ql_off] >> nib_shift) & 0x0Fu) |
                   ((static_cast<int>(blk[qh_off] >> (2 * t)) & 3) << 4)) -
                  32;
    return q;
}

__global__ void repack_q6k_i8_kernel(const uint8_t *__restrict__ src,
                                     uint8_t *__restrict__ dst, long long total_blocks)
{
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                             static_cast<int>(threadIdx.x)) >> 5;
    if (warp_global >= total_blocks)
        return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint8_t *blk = src + static_cast<size_t>(warp_global) * Q6K_BLOCK_BYTES;
    uint8_t *out = dst + static_cast<size_t>(warp_global) * kPackedBlockBytes;
    if (lane < 16)
        out[lane] = blk[192 + lane];
    if (lane == 16)
    {
        out[16] = blk[208];
        out[17] = blk[209];
    }
    unsigned long long pack = 0;
    const int base = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const unsigned long long b =
            static_cast<unsigned char>(static_cast<signed char>(
                q6k_decode_signed_elem(blk, base + j)));
        pack |= b << (8 * j);
    }
    *reinterpret_cast<unsigned long long *>(out + 32 + lane * 8) = pack;
}

template <int Tokens>
__global__ void __launch_bounds__(128, 4)
    gemv_q6k_i8_kernel(const uint4 *__restrict__ weights, const int *__restrict__ xq,
                       float *__restrict__ y, int nb, int N, int T)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kWordsPerChunk = 72;
    constexpr int kRowsPerBlock = 16;
    constexpr unsigned kFullMask = 0xffffffffu;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int sb = lane & 7;
    const int first = lane & 24;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid >> 3);
    const bool valid = row < N;
    const uint4 *wrow = weights + static_cast<size_t>(valid ? row : 0) *
                                     static_cast<size_t>(nb) *
                                     static_cast<size_t>(kPackedBlockU4);

    __shared__ int tile[2][Tokens][kWordsPerChunk];
    float sums[Tokens];
#pragma unroll
    for (int j = 0; j < Tokens; ++j)
        sums[j] = 0.0f;
    constexpr int kLoaders = 128 / Tokens;
    const int t_loader = tid / kLoaders;
    const int loader_lane = tid % kLoaders;

#pragma unroll 1
    for (int k = 0; k < nb; ++k)
    {
        const int slot = k & 1;
        const std::size_t base =
            (static_cast<std::size_t>(t_loader) * static_cast<std::size_t>(nb) +
             static_cast<std::size_t>(k)) * kWordsPerChunk;
#pragma unroll
        for (int offset = 0; offset < kWordsPerChunk; offset += kLoaders)
        {
            const int i = offset + loader_lane;
            if (i < kWordsPerChunk)
                tile[slot][t_loader][i] = (t_loader < T) ? __ldg(xq + base + i) : 0;
        }
        const uint4 *wb = wrow + static_cast<size_t>(k) * kPackedBlockU4;
        const uint4 w0 = __ldg(wb + 2 + sb * 2);
        const uint4 w1 = __ldg(wb + 3 + sb * 2);
        const uint8_t *wbb = reinterpret_cast<const uint8_t *>(wb);
        const uint16_t scpair =
            *reinterpret_cast<const uint16_t *>(wbb + sb * 2);
        const int sc0 = static_cast<int>(static_cast<int8_t>(scpair & 0xffu));
        const int sc1 = static_cast<int>(static_cast<int8_t>(scpair >> 8));
        unsigned d_bits = 0;
        if (sb == 0)
            d_bits = static_cast<unsigned>(wbb[16]) |
                     (static_cast<unsigned>(wbb[17]) << 8);
        d_bits = __shfl_sync(kFullMask, d_bits, first);
        const float d = half_bits_to_float(static_cast<uint16_t>(d_bits));
        __syncthreads();

#pragma unroll
        for (int j = 0; j < Tokens; ++j)
        {
            const int *act = &tile[slot][j][sb * 9];
            const unsigned ds = static_cast<unsigned>(act[0]);
            const float d8 = __half2float(__ushort_as_half(
                static_cast<unsigned short>(ds & 0xffffu)));
            int dot0 = 0;
            int dot1 = 0;
            dot0 = __dp4a(static_cast<int>(w0.x), act[1], dot0);
            dot0 = __dp4a(static_cast<int>(w0.y), act[2], dot0);
            dot0 = __dp4a(static_cast<int>(w0.z), act[3], dot0);
            dot0 = __dp4a(static_cast<int>(w0.w), act[4], dot0);
            dot1 = __dp4a(static_cast<int>(w1.x), act[5], dot1);
            dot1 = __dp4a(static_cast<int>(w1.y), act[6], dot1);
            dot1 = __dp4a(static_cast<int>(w1.z), act[7], dot1);
            dot1 = __dp4a(static_cast<int>(w1.w), act[8], dot1);
            const float combined =
                static_cast<float>(sc0) * static_cast<float>(dot0) +
                static_cast<float>(sc1) * static_cast<float>(dot1);
            sums[j] += d * d8 * combined;
        }
    }

#pragma unroll
    for (int j = 0; j < Tokens; ++j)
    {
        float sum = sums[j];
#pragma unroll
        for (int delta = 4; delta; delta >>= 1)
            sum += __shfl_down_sync(kFullMask, sum, delta, 8);
        if (sb == 0 && valid && j < T)
            y[static_cast<std::size_t>(j) * static_cast<std::size_t>(N) +
              static_cast<std::size_t>(row)] = sum;
    }
#else
    (void)weights; (void)xq; (void)y; (void)nb; (void)N; (void)T;
#endif
}

template <int Tokens>
void launch_q6k_i8(const uint4 *d_w, const int *d_xq, float *d_y, int n, int k, int rows,
                   int device_id, cudaStream_t stream)
{
    const int nb = k / QK_K;
    const int blocks = (n + 15) / 16;
    gemv_q6k_i8_kernel<Tokens><<<blocks, 128, 0, stream>>>(d_w, d_xq, d_y, nb, n, rows);
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(nb) * kPackedBlockBytes;
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "gemv_q6k_q8_1_rows_i8 launch",
                       w_bytes, k, n);
}

template <int Tokens>
void launch_q6k_rows(const uint8_t *d_w, const Q8_1Block *d_x_q8, float *d_y,
                     int n, int k, int rows, int device_id, cudaStream_t stream)
{
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    const int nb = k / QK_K;
    const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_q6k_q8_1_rows_kernel<Tokens><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        d_w, d_x_q8, d_y, n, nb, rows);
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "gemv_q6k_q8_1_rows launch",
                       w_bytes + x_bytes + y_bytes, k, n);
}

} // namespace

void gemv_q6k_q8_1_rows_cuda(const uint8_t *d_w, const Q8_1Block *d_x_q8, float *d_y,
                             int n, int k, int rows, int device_id, cudaStream_t stream)
{
    (void)q6k_row_bytes(k);
    if (k <= 0)
        throw std::invalid_argument("Q6_K CUDA gemv rows: K must be a positive multiple of 256");
    if (n < 0)
        throw std::invalid_argument("Q6_K CUDA gemv rows: N must be non-negative");
    if (rows < 1 || rows > 16)
        throw std::invalid_argument("Q6_K CUDA gemv rows: rows must be in [1, 16]");
    if (n == 0)
        return;
    if (d_w == nullptr || d_x_q8 == nullptr || d_y == nullptr)
        throw std::invalid_argument("Q6_K CUDA gemv rows: null device pointer");
    const std::size_t w_bytes = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    prepare_device(device_id, k, n, w_bytes + x_bytes + y_bytes, "gemv_q6k_q8_1_rows");
    if (rows <= 1)
        launch_q6k_rows<1>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else if (rows <= 4)
        launch_q6k_rows<4>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else if (rows <= 8)
        launch_q6k_rows<8>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
    else
        launch_q6k_rows<16>(d_w, d_x_q8, d_y, n, k, rows, device_id, stream);
}

std::size_t q6k_packed_i8_bytes(int n, int k)
{
    if (k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K packed bytes: K must be a positive multiple of 256");
    if (n < 0)
        throw std::invalid_argument("Q6_K packed bytes: N must be non-negative");
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k / QK_K) *
           kPackedBlockBytes;
}

void repack_q6k_to_i8_cuda(const uint8_t *d_src_q6k, uint8_t *d_dst_packed, int n, int k,
                           int device_id, cudaStream_t stream)
{
    if (n <= 0 || k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K repack: invalid n/k");
    if (d_src_q6k == nullptr || d_dst_packed == nullptr)
        throw std::invalid_argument("Q6_K repack: null pointer");
    const long long total_blocks = static_cast<long long>(n) * (k / QK_K);
    const std::size_t bytes = static_cast<std::size_t>(total_blocks) * Q6K_BLOCK_BYTES;
    prepare_device(device_id, k, n, bytes, "repack_q6k_to_i8");
    const int want_warps = 8;
    const int blocks = static_cast<int>((total_blocks + want_warps - 1) / want_warps);
    repack_q6k_i8_kernel<<<blocks, want_warps * 32, 0, stream>>>(d_src_q6k, d_dst_packed,
                                                                 total_blocks);
    LAJILAO_CUDA_CHECK(cudaGetLastError(), device_id, "repack_q6k_to_i8 launch", bytes, k, n);
}

void gemv_q6k_q8_1_rows_i8_cuda(const uint8_t *d_w_packed, const Q8_1Block *d_x_q8, float *d_y,
                                int n, int k, int rows, int device_id, cudaStream_t stream)
{
    if (k <= 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K i8 gemv: K must be a positive multiple of 256");
    if (n <= 0 || rows < 1 || rows > 16)
        throw std::invalid_argument("Q6_K i8 gemv: invalid n/rows");
    if (d_w_packed == nullptr || d_x_q8 == nullptr || d_y == nullptr)
        throw std::invalid_argument("Q6_K i8 gemv: null pointer");
    const std::size_t w_bytes = q6k_packed_i8_bytes(n, k);
    const std::size_t x_bytes = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(k / QK8_1) * Q8_1_BLOCK_BYTES;
    const std::size_t y_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n) *
                                sizeof(float);
    prepare_device(device_id, k, n, w_bytes + x_bytes + y_bytes, "gemv_q6k_q8_1_rows_i8");
    const auto *w = reinterpret_cast<const uint4 *>(d_w_packed);
    const auto *xq = reinterpret_cast<const int *>(d_x_q8);
    if (rows <= 1)
        launch_q6k_i8<1>(w, xq, d_y, n, k, rows, device_id, stream);
    else if (rows <= 4)
        launch_q6k_i8<4>(w, xq, d_y, n, k, rows, device_id, stream);
    else if (rows <= 8)
        launch_q6k_i8<8>(w, xq, d_y, n, k, rows, device_id, stream);
    else
        launch_q6k_i8<16>(w, xq, d_y, n, k, rows, device_id, stream);
}

} // namespace q6k
namespace q6k
{
std::size_t q6k_row_bytes(int k)
{
    if (k < 0 || (k % QK_K) != 0)
        throw std::invalid_argument("Q6_K row length must be a non-negative multiple of 256");
    return static_cast<std::size_t>(k / QK_K) * Q6K_BLOCK_BYTES;
}
}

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
        const float inv = inv_out;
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
        const float inv = inv_out;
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
        const float inv = inv_out;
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
        if (use_rope)
        {
            const double freq = 1.0 / pow(static_cast<double>(rope_base),
                                          (2.0 * static_cast<double>(tid)) /
                                              static_cast<double>(head_dim));
            double sn_d = 0.0, cs_d = 0.0;
            sincos(static_cast<double>(pos) * freq, &sn_d, &cs_d);
            const float sn = static_cast<float>(sn_d);
            const float cs = static_cast<float>(cs_d);
            const float rx0 = x0 * cs - x1 * sn;
            const float rx1 = x0 * sn + x1 * cs;
            x0 = rx0;
            x1 = rx1;
        }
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
        constexpr int kWidth = 128;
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
            const float s = dot * scale;
            const float nm = fmaxf(m, s);
            const float corr = (m > -INFINITY) ? expf(m - nm) : 0.0f;
            const float e = expf(s - nm);
            l = l * corr + e;
            m = nm;
            const __half2 vh0 = *reinterpret_cast<const __half2 *>(cache_v + off);
            const __half2 vh1 = *reinterpret_cast<const __half2 *>(cache_v + off + 2);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);
            a0 = a0 * corr + e * vf0.x;
            a1 = a1 * corr + e * vf0.y;
            a2 = a2 * corr + e * vf1.x;
            a3 = a3 * corr + e * vf1.y;
        }
        __shared__ float sh[kWarps][kWidth];
        __shared__ float sm[kWarps];
        __shared__ float sl[kWarps];
        __shared__ float sw[kWarps];
        sh[warp][dbase + 0] = a0;
        sh[warp][dbase + 1] = a1;
        sh[warp][dbase + 2] = a2;
        sh[warp][dbase + 3] = a3;
        if (lane == 0)
        {
            sm[warp] = m;
            sl[warp] = l;
        }
        __syncthreads();
        if (tid == 0)
        {
            float mx = sm[0];
            for (int w = 1; w < kWarps; ++w)
                mx = fmaxf(mx, sm[w]);
            float denom = 0.0f;
            for (int w = 0; w < kWarps; ++w)
            {
                sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
                denom += sl[w] * sw[w];
            }
            sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
        __syncthreads();
        if (tid < kWidth)
        {
            float v = 0.0f;
            for (int w = 0; w < kWarps; ++w)
                v += sh[w][tid] * sw[w];
            out[static_cast<size_t>(h) * static_cast<size_t>(head_dim) + tid] = v * sl[0];
        }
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
        if (use_rope)
        {
            const double freq = 1.0 / pow(static_cast<double>(rope_base),
                                          (2.0 * static_cast<double>(tid)) /
                                              static_cast<double>(head_dim));
            double sn_d = 0.0, cs_d = 0.0;
            sincos(static_cast<double>(pos) * freq, &sn_d, &cs_d);
            const float sn = static_cast<float>(sn_d);
            const float cs = static_cast<float>(cs_d);
            const float rx0 = x0 * cs - x1 * sn;
            const float rx1 = x0 * sn + x1 * cs;
            x0 = rx0;
            x1 = rx1;
        }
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
        constexpr int kWidth = 128;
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
            const float s = dot * scale;
            const float nm = fmaxf(m, s);
            const float corr = (m > -INFINITY) ? expf(m - nm) : 0.0f;
            const float e = expf(s - nm);
            l = l * corr + e;
            m = nm;
            const float vf0 = static_cast<float>(cache_v[off + 0]) * sv;
            const float vf1 = static_cast<float>(cache_v[off + 1]) * sv;
            const float vf2 = static_cast<float>(cache_v[off + 2]) * sv;
            const float vf3 = static_cast<float>(cache_v[off + 3]) * sv;
            a0 = a0 * corr + e * vf0;
            a1 = a1 * corr + e * vf1;
            a2 = a2 * corr + e * vf2;
            a3 = a3 * corr + e * vf3;
        }
        __shared__ float sh[kWarps][kWidth];
        __shared__ float sm[kWarps];
        __shared__ float sl[kWarps];
        __shared__ float sw[kWarps];
        sh[warp][dbase + 0] = a0;
        sh[warp][dbase + 1] = a1;
        sh[warp][dbase + 2] = a2;
        sh[warp][dbase + 3] = a3;
        if (lane == 0)
        {
            sm[warp] = m;
            sl[warp] = l;
        }
        __syncthreads();
        if (tid == 0)
        {
            float mx = sm[0];
            for (int w = 1; w < kWarps; ++w)
                mx = fmaxf(mx, sm[w]);
            float denom = 0.0f;
            for (int w = 0; w < kWarps; ++w)
            {
                sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
                denom += sl[w] * sw[w];
            }
            sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
        __syncthreads();
        if (tid < kWidth)
        {
            float v = 0.0f;
            for (int w = 0; w < kWarps; ++w)
                v += sh[w][tid] * sw[w];
            out[static_cast<size_t>(h) * static_cast<size_t>(head_dim) + tid] = v * sl[0];
        }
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
