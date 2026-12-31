// Dependency: implementation of attention declarations in glimmer_internal.hpp
// consumed by glimmer_model.cpp and glimmer_dflash.cpp.
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"
#include "glimmer_device_common.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

// 优化版 Glimmer 1.5 批量 QK norm+RoPE 与 causal GQA attention（sm_75）。
// Batched QK norm+RoPE and causal GQA attention for the optimized Glimmer 1.5 (sm_75).
//
// Only sm_75-legal primitives: FP16/FP32 arithmetic and conversion, __shfl_*,
// __ldg-style read-only pointers, expf/rsqrtf/sincos. No BF16 math, TF32, FP8,
// cp.async, TMA, wgmma, or __reduce_add_sync.



namespace batch_ops
{
    namespace
    {
        [[noreturn]] void throw_cuda_error(cudaError_t err, const char *expr, const char *op,
                                           int device, std::size_t bytes, const char *file,
                                           int line)
        {
            // Clear CUDA's per-thread sticky last-error state so a caught error
            // does not leak into later cudaGetLastError() calls.
            (void)cudaGetLastError();
            std::ostringstream msg;
            msg << "CUDA error in " << op << ": " << expr << " failed: device=" << device
                << " size=" << bytes << " code=" << static_cast<int>(err) << " ("
                << cudaGetErrorString(err) << ") at " << file << ":" << line;
            throw CudaError(msg.str());
        }

#define BATCH_OPS_CUDA_CHECK(expr, op, device, bytes)                                               \
    do                                                                                              \
    {                                                                                               \
        const cudaError_t batch_ops_err_ = (expr);                                                  \
        if (batch_ops_err_ != cudaSuccess)                                                          \
            throw_cuda_error(batch_ops_err_, #expr, (op), (device), (bytes), __FILE__, __LINE__);   \
    } while (0)

        [[noreturn]] void throw_invalid(const char *op, const std::string &detail)
        {
            throw std::invalid_argument(std::string(op) + ": " + detail);
        }

        void require_arg(bool cond, const char *op, const std::string &detail)
        {
            if (!cond)
                throw_invalid(op, detail);
        }

        // Sets `device` for an API call and restores the caller's previous device
        // on scope exit (including on exceptions).
        class DeviceGuard
        {
        public:
            // Switch to explicit `device`, restore previous on destruction.
            DeviceGuard(int device, const char *op, std::size_t bytes)
                : device_(device), previous_(-1), changed_(false)
            {
                int prev = -1;
                BATCH_OPS_CUDA_CHECK(cudaGetDevice(&prev), op, device_, bytes);
                previous_ = prev;
                if (prev != device_)
                {
                    BATCH_OPS_CUDA_CHECK(cudaSetDevice(device_), op, device_, bytes);
                    changed_ = true;
                }
            }

            ~DeviceGuard() noexcept
            {
                if (changed_)
                    (void)cudaSetDevice(previous_);
            }

            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;

            int device() const noexcept { return device_; }

        private:
            int device_ = -1;
            int previous_ = -1;
            bool changed_ = false;
        };

        std::size_t qk_bytes_estimate(int T, int n_head, int n_kv, int head_dim)
        {
            if (T <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0)
                return 0;
            const std::size_t elems =
                static_cast<std::size_t>(T) * static_cast<std::size_t>(head_dim) *
                static_cast<std::size_t>(n_head + 2 * n_kv);
            return elems * sizeof(float);
        }

        std::size_t attn_bytes_estimate(int T, int n_head, int n_kv, int head_dim)
        {
            if (T <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0)
                return 0;
            return static_cast<std::size_t>(T) * static_cast<std::size_t>(n_head) *
                   static_cast<std::size_t>(head_dim) * sizeof(float) * 2u;
        }

        void validate_qk_args(const float *q, const float *k, const float *v,
                              const float *q_norm, const float *k_norm,
                              const void *cache_k, const void *cache_v,
                              int pos0, int T, int n_head, int n_kv, int head_dim,
                              float eps, float rope_base, bool use_rope, const char *op)
        {
            require_arg(T >= 0, op, "T must be non-negative (got " + std::to_string(T) + ")");
            require_arg(pos0 >= 0, op,
                        "pos0 must be non-negative (got " + std::to_string(pos0) + ")");
            require_arg(pos0 <= std::numeric_limits<int>::max() - T, op,
                        "pos0 + T overflows int (pos0=" + std::to_string(pos0) +
                            ", T=" + std::to_string(T) + ")");
            require_arg(n_head > 0, op,
                        "n_head must be positive (got " + std::to_string(n_head) + ")");
            require_arg(n_kv > 0, op,
                        "n_kv must be positive (got " + std::to_string(n_kv) + ")");
            require_arg(n_head % n_kv == 0, op,
                        "n_head must be divisible by n_kv (n_head=" + std::to_string(n_head) +
                            ", n_kv=" + std::to_string(n_kv) + ")");
            require_arg(head_dim > 0, op,
                        "head_dim must be positive (got " + std::to_string(head_dim) + ")");
            require_arg((head_dim % 2) == 0, op,
                        "head_dim must be even for interleaved RoPE pairs (got " +
                            std::to_string(head_dim) + ")");
            require_arg(std::isfinite(eps) && eps > 0.0f, op,
                        "eps must be finite and positive (got " + std::to_string(eps) + ")");
            if (use_rope)
                require_arg(std::isfinite(rope_base) && rope_base > 0.0f, op,
                            "rope_base must be finite and positive when use_rope=true (got " +
                                std::to_string(rope_base) + ")");
            if (T == 0)
                return;
            require_arg(q != nullptr, op, "q must be non-null when T > 0");
            require_arg(k != nullptr, op, "k must be non-null when T > 0");
            require_arg(v != nullptr, op, "v must be non-null when T > 0");
            require_arg(q_norm != nullptr, op, "q_norm must be non-null when T > 0");
            require_arg(k_norm != nullptr, op, "k_norm must be non-null when T > 0");
            require_arg(cache_k != nullptr, op, "cache_k must be non-null when T > 0");
            require_arg(cache_v != nullptr, op, "cache_v must be non-null when T > 0");
        }

        int qk_block_dim(int head_dim)
        {
            const int pairs = head_dim / 2;
            int block = ((pairs + 31) / 32) * 32;
            if (block > 128)
                block = 128;
            if (block < 32)
                block = 32;
            return block;
        }

        __device__ __forceinline__ uint32_t floats_to_half2_bits(float lo, float hi)
        {
            const __half2 h = __floats2half2_rn(lo, hi);
            return *reinterpret_cast<const uint32_t *>(&h);
        }

        __device__ __forceinline__ int8_t quantize_i8(float x, float inv)
        {
            int v = __float2int_rn(x * inv);
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            return static_cast<int8_t>(v);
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

        // Grid: (n_head + n_kv, T). Block: up to 128 threads (4 warps) with a
        // full-warp RMSNorm reduction over head_dim/2 RoPE pairs.
        // INT8=true writes symmetric int8 K/V + one float scale per (pos, kv_head).
        template <bool INT8>
        __global__ void qk_norm_rope_kv_batch_kernel(float *__restrict__ q,
                                                     float *__restrict__ k,
                                                     const float *__restrict__ v,
                                                     const float *__restrict__ q_norm,
                                                     const float *__restrict__ k_norm,
                                                     void *__restrict__ cache_k,
                                                     void *__restrict__ cache_v,
                                                     float *__restrict__ scale_k,
                                                     float *__restrict__ scale_v,
                                                     int pos0,
                                                     int n_head, int n_kv,
                                                     int head_dim, float eps,
                                                     float rope_base, bool use_rope,
                                                     int cache_cap)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const bool is_q = (h < n_head);
            const int head = is_q ? h : (h - n_head);
            const int pos = pos0 + t;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int pairs = head_dim >> 1;

            float *xsrc = is_q ? q : k;
            const std::size_t src_row =
                is_q ? (static_cast<std::size_t>(t) * n_head + head) * head_dim
                     : (static_cast<std::size_t>(t) * n_kv + head) * head_dim;

            float sq = 0.0f;
            for (int i = tid; i < pairs; i += static_cast<int>(blockDim.x))
            {
                const int i0 = 2 * i;
                const float x0 = xsrc[src_row + i0];
                const float x1 = xsrc[src_row + i0 + 1];
                sq = fmaf(x0, x0, sq);
                sq = fmaf(x1, x1, sq);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, off);

            __shared__ float warp_sq[4];
            __shared__ float warp_kmax[4];
            __shared__ float warp_vmax[4];
            __shared__ float scale_inv[2];
            if (lane == 0)
                warp_sq[warp] = sq;
            __syncthreads();
            if (tid == 0)
            {
                float tot = 0.0f;
                const int nwarps = static_cast<int>(blockDim.x) >> 5;
                for (int w = 0; w < nwarps && w < 4; ++w)
                    tot += warp_sq[w];
                warp_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
            }
            __syncthreads();
            const float inv = warp_sq[0];
            const float *nw = is_q ? q_norm : k_norm;

            const int slot = (cache_cap > 0) ? (pos % cache_cap) : pos;
            const std::size_t cache_row =
                (static_cast<std::size_t>(slot) * n_kv + head) * head_dim;
            const float *vrow = v + (static_cast<std::size_t>(t) * n_kv + head) * head_dim;

            if constexpr (!INT8)
            {
                __half *cache_k_h = static_cast<__half *>(cache_k);
                __half *cache_v_h = static_cast<__half *>(cache_v);
                for (int i = tid; i < pairs; i += static_cast<int>(blockDim.x))
                {
                    const int i0 = 2 * i;
                    const int i1 = i0 + 1;
                    float x0 = xsrc[src_row + i0] * inv * nw[i0];
                    float x1 = xsrc[src_row + i1] * inv * nw[i1];
                    glimmer_dev::rope_apply_pair(x0, x1, i, pos, head_dim, rope_base,
                                                  use_rope);
                    xsrc[src_row + i0] = x0;
                    xsrc[src_row + i1] = x1;
                    if (!is_q)
                    {
                        cache_k_h[cache_row + i0] = __float2half_rn(x0);
                        cache_k_h[cache_row + i1] = __float2half_rn(x1);
                        cache_v_h[cache_row + i0] = __float2half_rn(vrow[i0]);
                        cache_v_h[cache_row + i1] = __float2half_rn(vrow[i1]);
                    }
                }
                return;
            }
            else
            {
                extern __shared__ float sh_k[];
                int8_t *cache_k_q = static_cast<int8_t *>(cache_k);
                int8_t *cache_v_q = static_cast<int8_t *>(cache_v);
                if (is_q)
                {
                    for (int i = tid; i < pairs; i += static_cast<int>(blockDim.x))
                    {
                        const int i0 = 2 * i;
                        const int i1 = i0 + 1;
                        float x0 = xsrc[src_row + i0] * inv * nw[i0];
                        float x1 = xsrc[src_row + i1] * inv * nw[i1];
                        glimmer_dev::rope_apply_pair(x0, x1, i, pos, head_dim, rope_base,
                                                      use_rope);
                        xsrc[src_row + i0] = x0;
                        xsrc[src_row + i1] = x1;
                    }
                    return;
                }
                int8_t *ck_row = cache_k_q + cache_row;
                int8_t *cv_row = cache_v_q + cache_row;
                if (pairs <= static_cast<int>(blockDim.x))
                {
                    // Fast path (all model configs): one pair per thread, keep K/V in
                    // registers across the amax reduction; no shared K staging or
                    // second global V load.
                    float x0 = 0.0f, x1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
                    float local_kmax = 0.0f;
                    float local_vmax = 0.0f;
                    if (tid < pairs)
                    {
                        const int i0 = 2 * tid;
                        const int i1 = i0 + 1;
                        x0 = xsrc[src_row + i0] * inv * nw[i0];
                        x1 = xsrc[src_row + i1] * inv * nw[i1];
                        glimmer_dev::rope_apply_pair(x0, x1, tid, pos, head_dim, rope_base,
                                                      use_rope);
                        xsrc[src_row + i0] = x0;
                        xsrc[src_row + i1] = x1;
                        v0 = vrow[i0];
                        v1 = vrow[i1];
                        local_kmax = fmaxf(fabsf(x0), fabsf(x1));
                        local_vmax = fmaxf(fabsf(v0), fabsf(v1));
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        local_kmax =
                            fmaxf(local_kmax, __shfl_xor_sync(0xffffffffu, local_kmax, off));
                        local_vmax =
                            fmaxf(local_vmax, __shfl_xor_sync(0xffffffffu, local_vmax, off));
                    }
                    if (lane == 0)
                    {
                        warp_kmax[warp] = local_kmax;
                        warp_vmax[warp] = local_vmax;
                    }
                    __syncthreads();
                    if (tid == 0)
                    {
                        float kmax = 0.0f, vmax = 0.0f;
                        const int nwarps = static_cast<int>(blockDim.x) >> 5;
                        for (int w = 0; w < nwarps && w < 4; ++w)
                        {
                            kmax = fmaxf(kmax, warp_kmax[w]);
                            vmax = fmaxf(vmax, warp_vmax[w]);
                        }
                        const std::size_t si =
                            static_cast<std::size_t>(slot) * n_kv +
                            static_cast<std::size_t>(head);
                        scale_k[si] = kmax / 127.0f;
                        scale_v[si] = vmax / 127.0f;
                        scale_inv[0] = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
                        scale_inv[1] = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
                    }
                    __syncthreads();
                    if (tid < pairs)
                    {
                        const int i0 = 2 * tid;
                        const int i1 = i0 + 1;
                        ck_row[i0] = quantize_i8(x0, scale_inv[0]);
                        ck_row[i1] = quantize_i8(x1, scale_inv[0]);
                        cv_row[i0] = quantize_i8(v0, scale_inv[1]);
                        cv_row[i1] = quantize_i8(v1, scale_inv[1]);
                    }
                    return;
                }
                float local_kmax = 0.0f;
                float local_vmax = 0.0f;
                for (int i = tid; i < pairs; i += static_cast<int>(blockDim.x))
                {
                    const int i0 = 2 * i;
                    const int i1 = i0 + 1;
                    float x0 = xsrc[src_row + i0] * inv * nw[i0];
                    float x1 = xsrc[src_row + i1] * inv * nw[i1];
                    glimmer_dev::rope_apply_pair(x0, x1, i, pos, head_dim, rope_base,
                                                  use_rope);
                    xsrc[src_row + i0] = x0;
                    xsrc[src_row + i1] = x1;
                    sh_k[i0] = x0;
                    sh_k[i1] = x1;
                    local_kmax = fmaxf(local_kmax, fmaxf(fabsf(x0), fabsf(x1)));
                    local_vmax = fmaxf(local_vmax, fmaxf(fabsf(vrow[i0]), fabsf(vrow[i1])));
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffffu, local_kmax, off));
                    local_vmax = fmaxf(local_vmax, __shfl_xor_sync(0xffffffffu, local_vmax, off));
                }
                if (lane == 0)
                {
                    warp_kmax[warp] = local_kmax;
                    warp_vmax[warp] = local_vmax;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float kmax = 0.0f, vmax = 0.0f;
                    const int nwarps = static_cast<int>(blockDim.x) >> 5;
                    for (int w = 0; w < nwarps && w < 4; ++w)
                    {
                        kmax = fmaxf(kmax, warp_kmax[w]);
                        vmax = fmaxf(vmax, warp_vmax[w]);
                    }
                    const std::size_t si =
                        static_cast<std::size_t>(slot) * n_kv + static_cast<std::size_t>(head);
                    scale_k[si] = kmax / 127.0f;
                    scale_v[si] = vmax / 127.0f;
                    scale_inv[0] = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
                    scale_inv[1] = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
                }
                __syncthreads();
                const float inv_k = scale_inv[0];
                const float inv_v = scale_inv[1];
                for (int i = tid; i < pairs; i += static_cast<int>(blockDim.x))
                {
                    const int i0 = 2 * i;
                    const int i1 = i0 + 1;
                    ck_row[i0] = quantize_i8(sh_k[i0], inv_k);
                    ck_row[i1] = quantize_i8(sh_k[i1], inv_k);
                    cv_row[i0] = quantize_i8(vrow[i0], inv_v);
                    cv_row[i1] = quantize_i8(vrow[i1], inv_v);
                }
            }
        }

        // Legacy path (T=1 parity, non-16 GQA ratios): head_dim == 128, one CTA
        // (4 warps) per (batch row, query head). Mirrors the baseline
        // single-token warp tiling. Grid: (n_head, T). Block: 128.
        template <bool INT8>
        __global__ void __launch_bounds__(128)
            gqa_attention_batch_128_kernel(const float *__restrict__ q,
                                           const void *__restrict__ cache_k,
                                           const void *__restrict__ cache_v,
                                           const float *__restrict__ scale_k,
                                           const float *__restrict__ scale_v,
                                           float *__restrict__ out,
                                           int pos0,
                                           int n_head, int n_kv, int sw_win,
                                           float scale, int cache_cap)
        {
            constexpr int kWarps = 4;
            constexpr int kWidth = 128;
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int kv_h = h / (n_head / n_kv);
            const int dbase = 4 * lane;
            const int pos = pos0 + t;
            const std::size_t q_row =
                (static_cast<std::size_t>(t) * n_head + h) * kWidth;
            const float *qr = q + q_row + dbase;
            const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];
            const __half *ck_h = static_cast<const __half *>(cache_k);
            const __half *cv_h = static_cast<const __half *>(cache_v);
            const int8_t *ck_q = static_cast<const int8_t *>(cache_k);
            const int8_t *cv_q = static_cast<const int8_t *>(cache_v);

            const int end_p = pos + 1;
            const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
            float m = -INFINITY;
            float l = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int p = p0 + warp; p < end_p; p += kWarps)
            {
                const int slot = (cache_cap > 0) ? (p % cache_cap) : p;
                const std::size_t off =
                    (static_cast<std::size_t>(slot) * n_kv + kv_h) * kWidth + dbase;
                float k0, k1, k2, k3, v0, v1, v2, v3;
                if constexpr (INT8)
                {
                    const std::size_t si =
                        static_cast<std::size_t>(slot) * n_kv +
                        static_cast<std::size_t>(kv_h);
                    const float sk = scale_k[si];
                    const float sv = scale_v[si];
                    k0 = static_cast<float>(ck_q[off + 0]) * sk;
                    k1 = static_cast<float>(ck_q[off + 1]) * sk;
                    k2 = static_cast<float>(ck_q[off + 2]) * sk;
                    k3 = static_cast<float>(ck_q[off + 3]) * sk;
                    v0 = static_cast<float>(cv_q[off + 0]) * sv;
                    v1 = static_cast<float>(cv_q[off + 1]) * sv;
                    v2 = static_cast<float>(cv_q[off + 2]) * sv;
                    v3 = static_cast<float>(cv_q[off + 3]) * sv;
                }
                else
                {
                    const __half2 kh0 = *reinterpret_cast<const __half2 *>(ck_h + off);
                    const __half2 kh1 = *reinterpret_cast<const __half2 *>(ck_h + off + 2);
                    const __half2 vh0 = *reinterpret_cast<const __half2 *>(cv_h + off);
                    const __half2 vh1 = *reinterpret_cast<const __half2 *>(cv_h + off + 2);
                    const float2 kf0 = __half22float2(kh0);
                    const float2 kf1 = __half22float2(kh1);
                    const float2 vf0 = __half22float2(vh0);
                    const float2 vf1 = __half22float2(vh1);
                    k0 = kf0.x;
                    k1 = kf0.y;
                    k2 = kf1.x;
                    k3 = kf1.y;
                    v0 = vf0.x;
                    v1 = vf0.y;
                    v2 = vf1.x;
                    v3 = vf1.y;
                }
                float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
                for (int off_s = 16; off_s > 0; off_s >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off_s);
                glimmer_dev::attention_update_4(dot * scale, m, l, a0, a1, a2, a3, v0, v1, v2,
                                                 v3);
            }

            glimmer_dev::attention_merge_4x128(
                warp, lane, tid, dbase, a0, a1, a2, a3, m, l, out + q_row);
        }

        // Optimized GQA-16 path: head_dim == 128, n_head / n_kv == 16.
        // Grid: (T, n_kv) so blocks sharing a KV head are launched together for
        // L2 locality. Block: 128 threads = 4 warps.
        //
        // Each CTA owns one (query token, kv_head): all 16 query heads sharing
        // that KV head form the M=16 rows of m16n8k8 MMA. Q fragments stay in
        // registers, O accumulators (16 heads x 128 dims) stay in 16x4 FP32
        // registers per thread, and the 4 warps split key positions into
        // disjoint blocks. For each key block of SUBTILES*8 keys:
        //   QK^T via m16n8k8 FP16 tensor cores (FP32 accumulate),
        //   block online softmax (one rescale of O per key block),
        //   PV via m16n8k8 with P converted to FP16 (FP32 accumulate).
        // Warp partial (m, l, O) are combined once in shared memory.
        // __launch_bounds__(128, 1) gives ptxas the full register budget for
        // load/MMA scheduling (255 regs, no spills; ~1.7x faster at T=16 ctx=10k).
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

        __global__ void gqa_attention_batch_128_gqa16_combine_kernel(
            const float *__restrict__ part_o, const float *__restrict__ part_m,
            const float *__restrict__ part_l, float *__restrict__ out, int T, int n_head,
            int n_kv, int num_splits)
        {
            const int t = static_cast<int>(blockIdx.x);
            const int kv_h = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            for (int idx = tid; idx < 16 * 128; idx += static_cast<int>(blockDim.x))
            {
                const int h = idx >> 7;
                const int d = idx & 127;
                float mx = -INFINITY;
                for (int s = 0; s < num_splits; ++s)
                {
                    const std::size_t head_idx =
                        ((static_cast<std::size_t>(s) * static_cast<std::size_t>(T) +
                          static_cast<std::size_t>(t)) *
                             static_cast<std::size_t>(n_kv) +
                         static_cast<std::size_t>(kv_h)) *
                            16u +
                        static_cast<std::size_t>(h);
                    if (part_l[head_idx] > 0.0f)
                        mx = fmaxf(mx, part_m[head_idx]);
                }
                float denom = 0.0f;
                float acc = 0.0f;
                if (mx > -INFINITY / 2.0f)
                {
                    for (int s = 0; s < num_splits; ++s)
                    {
                        const std::size_t head_idx =
                            ((static_cast<std::size_t>(s) * static_cast<std::size_t>(T) +
                              static_cast<std::size_t>(t)) *
                                 static_cast<std::size_t>(n_kv) +
                             static_cast<std::size_t>(kv_h)) *
                                16u +
                            static_cast<std::size_t>(h);
                        if (part_l[head_idx] <= 0.0f)
                            continue;
                        const float e = __expf(part_m[head_idx] - mx);
                        denom += part_l[head_idx] * e;
                        acc += part_o[head_idx * 128u + static_cast<std::size_t>(d)] * e;
                    }
                }
                const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                const std::size_t out_row =
                    (static_cast<std::size_t>(t) * n_head +
                     static_cast<std::size_t>(kv_h * 16 + h)) *
                    128u;
                out[out_row + static_cast<std::size_t>(d)] = acc * inv;
            }
        }

        // Generic path for any head_dim in [1, 256]: one warp per (row, head),
        // each lane owns up to 8 dimensions (lane + 32*j), online softmax.
        // Grid: (n_head, T). Block: 32.
        template <bool INT8>
        __global__ void gqa_attention_batch_generic_kernel(const float *__restrict__ q,
                                                           const void *__restrict__ cache_k,
                                                           const void *__restrict__ cache_v,
                                                           const float *__restrict__ scale_k,
                                                           const float *__restrict__ scale_v,
                                                           float *__restrict__ out,
                                                           int pos0,
                                                           int n_head, int n_kv,
                                                           int head_dim, int sw_win,
                                                           float scale, int cache_cap)
        {
            constexpr int kMaxDimsPerLane = 8;
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const int lane = static_cast<int>(threadIdx.x);
            const int kv_h = h / (n_head / n_kv);
            const int pos = pos0 + t;
            const int end_p = pos + 1;
            const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
            const __half *ck_h = static_cast<const __half *>(cache_k);
            const __half *cv_h = static_cast<const __half *>(cache_v);
            const int8_t *ck_q = static_cast<const int8_t *>(cache_k);
            const int8_t *cv_q = static_cast<const int8_t *>(cache_v);

            const std::size_t q_row =
                (static_cast<std::size_t>(t) * n_head + h) * head_dim;
            float qv[kMaxDimsPerLane];
            float acc[kMaxDimsPerLane];
#pragma unroll
            for (int j = 0; j < kMaxDimsPerLane; ++j)
            {
                const int d = lane + 32 * j;
                qv[j] = (d < head_dim) ? q[q_row + d] : 0.0f;
                acc[j] = 0.0f;
            }

            float m = -INFINITY;
            float l = 0.0f;
            for (int p = p0; p < end_p; ++p)
            {
                const int slot = (cache_cap > 0) ? (p % cache_cap) : p;
                const std::size_t off =
                    (static_cast<std::size_t>(slot) * n_kv + kv_h) * head_dim;
                const std::size_t si =
                    static_cast<std::size_t>(slot) * n_kv + static_cast<std::size_t>(kv_h);
                const float sk = INT8 ? scale_k[si] : 1.0f;
                const float sv = INT8 ? scale_v[si] : 1.0f;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kMaxDimsPerLane; ++j)
                {
                    const int d = lane + 32 * j;
                    if (d < head_dim)
                    {
                        const float kv = INT8 ? static_cast<float>(ck_q[off + d]) * sk
                                             : __half2float(ck_h[off + d]);
                        dot += qv[j] * kv;
                    }
                }
#pragma unroll
                for (int off_s = 16; off_s > 0; off_s >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off_s);
                const float s = dot * scale;
                const float nm = fmaxf(m, s);
                const float corr = (m > -INFINITY) ? expf(m - nm) : 0.0f;
                const float e = expf(s - nm);
                l = l * corr + e;
                m = nm;
#pragma unroll
                for (int j = 0; j < kMaxDimsPerLane; ++j)
                {
                    const int d = lane + 32 * j;
                    if (d < head_dim)
                    {
                        const float vv = INT8 ? static_cast<float>(cv_q[off + d]) * sv
                                             : __half2float(cv_h[off + d]);
                        acc[j] = acc[j] * corr + e * vv;
                    }
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
            for (int j = 0; j < kMaxDimsPerLane; ++j)
            {
                const int d = lane + 32 * j;
                if (d < head_dim)
                    out[q_row + d] = acc[j] * inv_l;
            }
        }

        template <bool INT8>
        void launch_qk(float *q, float *k, const float *v,
                       const float *q_norm, const float *k_norm, void *cache_k,
                       void *cache_v, float *scale_k, float *scale_v, int pos0, int T,
                       int n_head, int n_kv, int head_dim, float eps, float rope_base,
                       bool use_rope, int device, cudaStream_t stream, std::size_t bytes,
                       const char *op, int cache_cap)
        {
            const int block = qk_block_dim(head_dim);
            const dim3 grid(static_cast<unsigned>(n_head + n_kv), static_cast<unsigned>(T));
            const std::size_t smem =
                INT8 ? static_cast<std::size_t>(head_dim) * sizeof(float) : 0;
            qk_norm_rope_kv_batch_kernel<INT8><<<grid, block, smem, stream>>>(
                q, k, v, q_norm, k_norm, cache_k, cache_v, scale_k, scale_v, pos0, n_head,
                n_kv, head_dim, eps, rope_base, use_rope, cache_cap);
            BATCH_OPS_CUDA_CHECK(cudaGetLastError(), op, device, bytes);
        }

        void validate_attn_args(const float *q, const void *cache_k, const void *cache_v,
                                const float *out, int pos0, int T, int n_head, int n_kv,
                                int head_dim, float scale, const char *op)
        {
            require_arg(T >= 0, op, "T must be non-negative (got " + std::to_string(T) + ")");
            require_arg(pos0 >= 0, op,
                        "pos0 must be non-negative (got " + std::to_string(pos0) + ")");
            require_arg(pos0 <= std::numeric_limits<int>::max() - T, op,
                        "pos0 + T overflows int (pos0=" + std::to_string(pos0) +
                            ", T=" + std::to_string(T) + ")");
            require_arg(n_head > 0, op,
                        "n_head must be positive (got " + std::to_string(n_head) + ")");
            require_arg(n_kv > 0, op,
                        "n_kv must be positive (got " + std::to_string(n_kv) + ")");
            require_arg(n_head % n_kv == 0, op,
                        "n_head must be divisible by n_kv (n_head=" + std::to_string(n_head) +
                            ", n_kv=" + std::to_string(n_kv) + ")");
            require_arg(head_dim > 0 && head_dim <= 256, op,
                        "head_dim must be in [1, 256] (got " + std::to_string(head_dim) + ")");
            require_arg(std::isfinite(scale), op,
                        "scale must be finite (got " + std::to_string(scale) + ")");
            if (T == 0)
                return;
            require_arg(q != nullptr, op, "q must be non-null when T > 0");
            require_arg(cache_k != nullptr, op, "cache_k must be non-null when T > 0");
            require_arg(cache_v != nullptr, op, "cache_v must be non-null when T > 0");
            require_arg(out != nullptr, op, "out must be non-null when T > 0");
        }

        template <bool INT8>
        void launch_attn(const float *q, const void *cache_k, const void *cache_v,
                         const float *scale_k, const float *scale_v, float *out,
                         int pos0, int T, int n_head, int n_kv, int head_dim,
                         int sliding_window, float scale, int device, cudaStream_t stream,
                         std::size_t bytes, const char *op, float *split_workspace,
                         int cache_cap)
        {
            if (head_dim == 128 && (n_head / n_kv) == 16 && T >= 1)
            {
                const bool split_ok =
                    split_workspace != nullptr && T <= 16 && pos0 + T >= 256 &&
                    T * n_kv <= 16 && std::getenv("LAJILAO_DISABLE_SPLIT_KV") == nullptr;
                if (split_ok)
                {
                    const int splits = (T * n_kv <= 8) ? 8 : 4;
                    const std::size_t head_count =
                        static_cast<std::size_t>(splits) * static_cast<std::size_t>(T) *
                        static_cast<std::size_t>(n_kv) * 16u;
                    float *part_o = split_workspace;
                    float *part_m = part_o + head_count * 128u;
                    float *part_l = part_m + head_count;
                    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_kv),
                                    static_cast<unsigned>(splits));
                    gqa_attention_batch_128_gqa16_kernel<4, INT8><<<grid, 128, 0, stream>>>(
                        q, cache_k, cache_v, scale_k, scale_v, out, pos0, n_head, n_kv,
                        sliding_window, scale, splits, part_o, part_m, part_l, cache_cap);
                    const dim3 cgrid(static_cast<unsigned>(T),
                                     static_cast<unsigned>(n_kv));
                    gqa_attention_batch_128_gqa16_combine_kernel<<<cgrid, 256, 0, stream>>>(
                        part_o, part_m, part_l, out, T, n_head, n_kv, splits);
                }
                else
                {
                    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_kv));
                    gqa_attention_batch_128_gqa16_kernel<4, INT8><<<grid, 128, 0, stream>>>(
                        q, cache_k, cache_v, scale_k, scale_v, out, pos0, n_head, n_kv,
                        sliding_window, scale, 1, nullptr, nullptr, nullptr, cache_cap);
                }
            }
            else if (head_dim == 128)
            {
                const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
                gqa_attention_batch_128_kernel<INT8><<<grid, 128, 0, stream>>>(
                    q, cache_k, cache_v, scale_k, scale_v, out, pos0, n_head, n_kv,
                    sliding_window, scale, cache_cap);
            }
            else
            {
                const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
                gqa_attention_batch_generic_kernel<INT8><<<grid, 32, 0, stream>>>(
                    q, cache_k, cache_v, scale_k, scale_v, out, pos0, n_head, n_kv,
                    head_dim, sliding_window, scale, cache_cap);
            }
            BATCH_OPS_CUDA_CHECK(cudaGetLastError(), op, device, bytes);
        }

    } // namespace

    void qk_norm_rope_kv_batch_on_device(float *q, float *k, const float *v,
                                         const float *q_norm, const float *k_norm,
                                         void *cache_k, void *cache_v,
                                         int pos0, int T, int n_head, int n_kv, int head_dim,
                                         float eps, float rope_base, bool use_rope,
                                         int device_id, cudaStream_t stream, int cache_cap)
    {
        const char *op = "qk_norm_rope_kv_batch_on_device";
        const std::size_t bytes = qk_bytes_estimate(T, n_head, n_kv, head_dim);
        DeviceGuard guard(device_id, op, bytes);
        require_arg(cache_cap >= 0, op,
                    "cache_cap must be non-negative (got " + std::to_string(cache_cap) +
                        ")");
        validate_qk_args(q, k, v, q_norm, k_norm, cache_k, cache_v, pos0, T, n_head, n_kv,
                         head_dim, eps, rope_base, use_rope, op);
        if (T == 0)
            return;
        launch_qk<false>(q, k, v, q_norm, k_norm, cache_k, cache_v, nullptr, nullptr,
                         pos0, T, n_head, n_kv, head_dim, eps, rope_base, use_rope,
                         guard.device(), stream, bytes, op, cache_cap);
    }

    void qk_norm_rope_kv_batch_int8_on_device(float *q, float *k, const float *v,
                                              const float *q_norm, const float *k_norm,
                                              int8_t *cache_k, int8_t *cache_v,
                                              float *cache_k_scale, float *cache_v_scale,
                                              int pos0, int T, int n_head, int n_kv,
                                              int head_dim, float eps, float rope_base,
                                              bool use_rope, int device_id,
                                              cudaStream_t stream, int cache_cap)
    {
        const char *op = "qk_norm_rope_kv_batch_int8_on_device";
        const std::size_t bytes = qk_bytes_estimate(T, n_head, n_kv, head_dim);
        DeviceGuard guard(device_id, op, bytes);
        require_arg(cache_cap >= 0, op,
                    "cache_cap must be non-negative (got " + std::to_string(cache_cap) +
                        ")");
        require_arg(head_dim > 4, op,
                    "INT8 KV cache requires head_dim > 4 (got " +
                        std::to_string(head_dim) + ")");
        validate_qk_args(q, k, v, q_norm, k_norm, cache_k, cache_v, pos0, T, n_head, n_kv,
                         head_dim, eps, rope_base, use_rope, op);
        if (T == 0)
            return;
        require_arg(cache_k_scale != nullptr, op,
                    "cache_k_scale must be non-null when T > 0");
        require_arg(cache_v_scale != nullptr, op,
                    "cache_v_scale must be non-null when T > 0");
        launch_qk<true>(q, k, v, q_norm, k_norm, cache_k, cache_v, cache_k_scale,
                        cache_v_scale, pos0, T, n_head, n_kv, head_dim, eps, rope_base,
                        use_rope, guard.device(), stream, bytes, op, cache_cap);
    }

    void gqa_attention_batch_on_device(const float *q, const void *cache_k,
                                       const void *cache_v, float *out,
                                       int pos0, int T, int n_head, int n_kv, int head_dim,
                                       int sliding_window, float scale,
                                       int device_id, cudaStream_t stream,
                                       float *split_workspace, int cache_cap)
    {
        const char *op = "gqa_attention_batch_on_device";
        const std::size_t bytes = attn_bytes_estimate(T, n_head, n_kv, head_dim);
        DeviceGuard guard(device_id, op, bytes);
        require_arg(cache_cap >= 0, op,
                    "cache_cap must be non-negative (got " + std::to_string(cache_cap) +
                        ")");
        validate_attn_args(q, cache_k, cache_v, out, pos0, T, n_head, n_kv, head_dim,
                           scale, op);
        if (T == 0)
            return;
        launch_attn<false>(q, cache_k, cache_v, nullptr, nullptr, out, pos0, T, n_head,
                           n_kv, head_dim, sliding_window, scale, guard.device(), stream,
                           bytes, op, split_workspace, cache_cap);
    }

    namespace
    {
        __global__ void __launch_bounds__(128) gqa_decode_mma_tp_combine_kernel(
            const float *__restrict__ part_o, const float *__restrict__ part_m,
            const float *__restrict__ part_l, float *__restrict__ out, int splits)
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
            out[head * 128 + d] = acc * inv;
        }
    } // namespace

    namespace
    {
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

    void gqa_attention_decode_mma_tp_q8(const float *q, const void *cache_k,
                                        const void *cache_v, const int32_t *pos_dev,
                                        int pos, void *out_q8, int splits, float scale,
                                        float *workspace, int device_id,
                                        cudaStream_t stream)
    {
        const std::size_t part_heads = static_cast<std::size_t>(splits) * 16u;
        float *part_o = workspace;
        float *part_m = part_o + part_heads * 128u;
        float *part_l = part_m + part_heads;
        const dim3 grid(1u, 1u, static_cast<unsigned>(splits));
        gqa_attention_batch_128_gqa16_kernel<4, false><<<grid, 128, 0, stream>>>(
            q, cache_k, cache_v, nullptr, nullptr, nullptr, pos, 16, 1, 0, scale, splits,
            part_o, part_m, part_l, 0, pos_dev);
        BATCH_OPS_CUDA_CHECK(cudaGetLastError(), "gqa_decode_mma_tp_q8", device_id, 0);
        gqa_decode_mma_tp_combine_q8_kernel<<<16, 128, 0, stream>>>(
            part_o, part_m, part_l, out_q8, splits);
        BATCH_OPS_CUDA_CHECK(cudaGetLastError(), "gqa_decode_mma_tp_q8 combine", device_id,
                             0);
    }

    void gqa_attention_decode_mma_tp(const float *q, const void *cache_k,
                                     const void *cache_v, const int32_t *pos_dev, int pos,
                                     float *out, int splits, float scale,
                                     float *workspace, int device_id,
                                     cudaStream_t stream)
    {
        const std::size_t part_heads = static_cast<std::size_t>(splits) * 16u;
        float *part_o = workspace;
        float *part_m = part_o + part_heads * 128u;
        float *part_l = part_m + part_heads;
        const dim3 grid(1u, 1u, static_cast<unsigned>(splits));
        gqa_attention_batch_128_gqa16_kernel<4, false><<<grid, 128, 0, stream>>>(
            q, cache_k, cache_v, nullptr, nullptr, out, pos, 16, 1, 0, scale, splits,
            part_o, part_m, part_l, 0, pos_dev);
        BATCH_OPS_CUDA_CHECK(cudaGetLastError(), "gqa_decode_mma_tp", device_id, 0);
        gqa_decode_mma_tp_combine_kernel<<<16, 128, 0, stream>>>(part_o, part_m, part_l, out,
                                                                 splits);
        BATCH_OPS_CUDA_CHECK(cudaGetLastError(), "gqa_decode_mma_tp combine", device_id, 0);
    }

    void gqa_attention_batch_int8_on_device(const float *q, const int8_t *cache_k,
                                            const int8_t *cache_v,
                                            const float *cache_k_scale,
                                            const float *cache_v_scale, float *out,
                                            int pos0, int T, int n_head, int n_kv,
                                            int head_dim, int sliding_window, float scale,
                                            int device_id, cudaStream_t stream,
                                            float *split_workspace, int cache_cap)
    {
        const char *op = "gqa_attention_batch_int8_on_device";
        const std::size_t bytes = attn_bytes_estimate(T, n_head, n_kv, head_dim);
        DeviceGuard guard(device_id, op, bytes);
        require_arg(cache_cap >= 0, op,
                    "cache_cap must be non-negative (got " + std::to_string(cache_cap) +
                        ")");
        require_arg(head_dim > 4, op,
                    "INT8 KV cache requires head_dim > 4 (got " +
                        std::to_string(head_dim) + ")");
        validate_attn_args(q, cache_k, cache_v, out, pos0, T, n_head, n_kv, head_dim,
                           scale, op);
        if (T == 0)
            return;
        require_arg(cache_k_scale != nullptr, op,
                    "cache_k_scale must be non-null when T > 0");
        require_arg(cache_v_scale != nullptr, op,
                    "cache_v_scale must be non-null when T > 0");
        launch_attn<true>(q, cache_k, cache_v, cache_k_scale, cache_v_scale, out, pos0, T,
                          n_head, n_kv, head_dim, sliding_window, scale, guard.device(),
                          stream, bytes, op, split_workspace, cache_cap);
    }

} // namespace batch_ops