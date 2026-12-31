// Cascade-3 batched prefill kernels (sm_75): dequant to FP16, batched norms,
// Mamba2 sequence conv/scan, causal NoPE attention, router/expert routing.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __device__ __forceinline__ uint16_t f32_to_f16_rn(float v)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
            return __half_as_ushort(__float2half_rn(v));
#else
            return 0;
#endif
        }

        // ---------------- weight dequant to FP16 ----------------
        __global__ void __launch_bounds__(256) dequant_q5_0_f16_kernel(
            const uint8_t *__restrict__ src, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk_idx =
                static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
            if (blk_idx >= n_blocks)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const uint8_t *blk = src + static_cast<size_t>(blk_idx) * kQ5BlockBytes;
            const float d = f16_bits_to_f32(load_u16_unaligned(blk));
            const uint32_t qh = load_u32_unaligned(blk + 2);
            const uint8_t *qs = blk + 6;
            const int nib = (lane < 16) ? (qs[lane] & 0x0F) : (qs[lane - 16] >> 4);
            const int val = (nib | (((qh >> lane) & 1u) << 4)) - 16;
            dst[blk_idx * 32 + lane] = f32_to_f16_rn(d * static_cast<float>(val));
        }

        __global__ void __launch_bounds__(256) dequant_q8_0_f16_kernel(
            const uint8_t *__restrict__ src, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk_idx =
                static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
            if (blk_idx >= n_blocks)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const uint8_t *blk = src + static_cast<size_t>(blk_idx) * kQ8BlockBytes;
            const float d = f16_bits_to_f32(load_u16_unaligned(blk));
            const int8_t q = static_cast<int8_t>(blk[2 + lane]);
            dst[blk_idx * 32 + lane] = f32_to_f16_rn(d * static_cast<float>(q));
        }

        __device__ __forceinline__ void q_k_scale_min(const uint8_t *scales, int j,
                                                      uint8_t &sc, uint8_t &mn)
        {
            if (j < 4)
            {
                sc = scales[j] & 63u;
                mn = scales[j + 4] & 63u;
            }
            else
            {
                sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) |
                                          ((scales[j - 4] >> 6) << 4));
                mn = static_cast<uint8_t>((scales[j + 4] >> 4) |
                                          ((scales[j] >> 6) << 4));
            }
        }

        __global__ void __launch_bounds__(256) dequant_q4_k_f16_kernel(
            const uint8_t *__restrict__ src, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk_idx = blockIdx.x;
            if (blk_idx >= n_blocks)
                return;
            const int i = static_cast<int>(threadIdx.x);
            const uint8_t *blk = src + static_cast<size_t>(blk_idx) * 144u;
            const float d = f16_bits_to_f32(load_u16_unaligned(blk));
            const float dmin = f16_bits_to_f32(load_u16_unaligned(blk + 2));
            const uint8_t *scales = blk + 4;
            const uint8_t *qs = blk + 16;
            const int g = i / 64;
            const int rem = i % 64;
            const int hi = rem >= 32 ? 1 : 0;
            const int l = rem % 32;
            const int sub = g * 2 + hi;
            uint8_t sc = 0, mn = 0;
            q_k_scale_min(scales, sub, sc, mn);
            const uint8_t qb = qs[g * 32 + l];
            const int q = hi ? (qb >> 4) : (qb & 0x0F);
            const float val = d * static_cast<float>(sc) * static_cast<float>(q) -
                              dmin * static_cast<float>(mn);
            dst[blk_idx * 256 + i] = f32_to_f16_rn(val);
        }

        __global__ void __launch_bounds__(256) dequant_q5_k_f16_kernel(
            const uint8_t *__restrict__ src, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk_idx = blockIdx.x;
            if (blk_idx >= n_blocks)
                return;
            const int i = static_cast<int>(threadIdx.x);
            const uint8_t *blk = src + static_cast<size_t>(blk_idx) * 176u;
            const float d = f16_bits_to_f32(load_u16_unaligned(blk));
            const float dmin = f16_bits_to_f32(load_u16_unaligned(blk + 2));
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            const int g = i / 64;
            const int rem = i % 64;
            const int hi = rem >= 32 ? 1 : 0;
            const int l = rem % 32;
            const int sub = g * 2 + hi;
            uint8_t sc = 0, mn = 0;
            q_k_scale_min(scales, sub, sc, mn);
            const uint8_t ql = qs[g * 32 + l];
            int q = hi ? (ql >> 4) : (ql & 0x0F);
            if (qh[l] & static_cast<uint8_t>(1u << (2 * g + hi)))
                q += 16;
            const float val = d * static_cast<float>(sc) * static_cast<float>(q) -
                              dmin * static_cast<float>(mn);
            dst[blk_idx * 256 + i] = f32_to_f16_rn(val);
        }

        __global__ void __launch_bounds__(256) dequant_q6_k_f16_kernel(
            const uint8_t *__restrict__ src, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk_idx = blockIdx.x;
            if (blk_idx >= n_blocks)
                return;
            const int i = static_cast<int>(threadIdx.x);
            const uint8_t *blk = src + static_cast<size_t>(blk_idx) * 210u;
            const float d = f16_bits_to_f32(load_u16_unaligned(blk));
            const uint8_t *ql = blk + 2;
            const uint8_t *qh = blk + 130;
            const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 162);
            const int h = i / 128;
            const int rem = i % 128;
            const int grp = rem / 32;
            const int l = rem % 32;
            const int ql_base = h * 64;
            const int qh_base = h * 32;
            const int sc_base = h * 8;
            const int is = l / 16;
            int q = 0;
            int scv = 0;
            if (grp == 0)
            {
                q = (ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4);
                scv = sc[sc_base + is + 0];
            }
            else if (grp == 1)
            {
                q = (ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4);
                scv = sc[sc_base + is + 2];
            }
            else if (grp == 2)
            {
                q = (ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4);
                scv = sc[sc_base + is + 4];
            }
            else
            {
                q = (ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4);
                scv = sc[sc_base + is + 6];
            }
            const float val = d * static_cast<float>(scv) * static_cast<float>(q - 32);
            dst[blk_idx * 256 + i] = f32_to_f16_rn(val);
        }

        // ---------------- batched norms / activation ----------------
        __global__ void __launch_bounds__(256) rmsnorm_batch_kernel(
            const float *__restrict__ x, const float *__restrict__ w,
            uint16_t *__restrict__ out_f16, float *__restrict__ out_f32, int n, float eps)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *xr = x + static_cast<size_t>(row) * n;
            float ss = 0.0f;
            for (int i = tid; i < n; i += 256)
                ss = fmaf(xr[i], xr[i], ss);
            ss = warp_sum_all(ss);
            __shared__ float red[8];
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv_s;
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv_s = rsqrtf(total / static_cast<float>(n) + eps);
            }
            __syncthreads();
            const float inv = inv_s;
            uint16_t *o16 = out_f16 ? out_f16 + static_cast<size_t>(row) * n : nullptr;
            float *o32 = out_f32 ? out_f32 + static_cast<size_t>(row) * n : nullptr;
            for (int i = tid; i < n; i += 256)
            {
                const float v = xr[i] * inv * w[i];
                if (o16)
                    o16[i] = f32_to_f16_rn(v);
                if (o32)
                    o32[i] = v;
            }
        }

        __global__ void __launch_bounds__(256) residual_add_batch_kernel(
            float *__restrict__ h, const float *__restrict__ d, int64_t n)
        {
            const int64_t i =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (i < n)
                h[i] += d[i];
        }

        __global__ void __launch_bounds__(256) relu2_f32_to_f16_kernel(
            const float *__restrict__ src, uint16_t *__restrict__ dst, int64_t n)
        {
            const int64_t i =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (i >= n)
                return;
            const float v = src[i];
            const float a = v > 0.0f ? v : 0.0f;
            dst[i] = f32_to_f16_rn(a * a);
        }

        // ---------------- Mamba2 sequence kernels ----------------
        __global__ void __launch_bounds__(256) mamba_conv_seq_kernel(
            const float *__restrict__ proj, int proj_stride, int xbc_offset,
            const float *__restrict__ conv_w, const float *__restrict__ conv_b,
            float *__restrict__ hist, float *__restrict__ conv_out, int conv_dim, int T)
        {
            const int64_t total = static_cast<int64_t>(T) * conv_dim;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int t = static_cast<int>(idx / conv_dim);
            const int ch = static_cast<int>(idx - static_cast<int64_t>(t) * conv_dim);
            auto get_input = [&](int u) -> float
            {
                if (u >= 0)
                    return proj[static_cast<size_t>(u) * proj_stride + xbc_offset + ch];
                return hist[static_cast<size_t>(u + 3) * conv_dim + ch];
            };
            const float *w = conv_w + static_cast<size_t>(ch) * 4;
            const float v = w[0] * get_input(t - 3) + w[1] * get_input(t - 2) +
                            w[2] * get_input(t - 1) + w[3] * get_input(t) + conv_b[ch];
            conv_out[idx] = silu_f(v);
        }

        __global__ void __launch_bounds__(256) mamba_conv_hist_update_kernel(
            const float *__restrict__ proj, int proj_stride, int xbc_offset,
            float *__restrict__ hist, int conv_dim, int T)
        {
            const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (ch >= conv_dim)
                return;
            auto get_input = [&](int u) -> float
            {
                if (u >= 0)
                    return proj[static_cast<size_t>(u) * proj_stride + xbc_offset + ch];
                return hist[static_cast<size_t>(u + 3) * conv_dim + ch];
            };
            if (T >= 3)
            {
                hist[ch] = get_input(T - 3);
                hist[conv_dim + ch] = get_input(T - 2);
                hist[2 * conv_dim + ch] = get_input(T - 1);
            }
            else
            {
                float a = get_input(-3);
                float b = get_input(-2);
                float c = get_input(-1);
                for (int t = 0; t < T; ++t)
                {
                    const float x = get_input(t);
                    a = b;
                    b = c;
                    c = x;
                }
                hist[ch] = a;
                hist[conv_dim + ch] = b;
                hist[2 * conv_dim + ch] = c;
            }
        }

        // One block per head, 512 threads = 8 chunks of 16 state entries per
        // head_dim element; state kept in shared memory [128 state][64 dim].
        __global__ void __launch_bounds__(512) mamba_scan_seq_kernel(
            const float *__restrict__ conv_out, const float *__restrict__ dt_raw,
            int dt_stride, const float *__restrict__ dt_bias,
            const float *__restrict__ ssm_a, const float *__restrict__ ssm_d,
            float *__restrict__ state, float *__restrict__ yraw, int T)
        {
            __shared__ float sh_B[2][kMambaState];
            __shared__ float sh_C[2][kMambaState];
            __shared__ float sh_y[2][8][kMambaHeadDim];
            __shared__ float sh_dt[2][2];
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int q = tid >> 6; // 0..7 state chunk
            const int d = tid & 63;
            const int n0 = q * 16;
            float st[16];
            float *gst = state + (static_cast<size_t>(h) * kMambaState + n0) * kMambaHeadDim + d;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                st[i] = gst[i * kMambaHeadDim];
            const int g = h / (kMambaHeads / kMambaGroups);
            const float d_bias = dt_bias[h];
            const float a = ssm_a[h];
            const float dskip = ssm_d[h];
            auto prefetch = [&](int t, int par)
            {
                const float *conv_t = conv_out + static_cast<size_t>(t) * kMambaConvDim;
                if (tid < kMambaState)
                {
                    sh_B[par][tid] = conv_t[kMambaInner + g * kMambaState + tid];
                    sh_C[par][tid] = conv_t[kMambaInner + kMambaGroups * kMambaState +
                                            g * kMambaState + tid];
                }
                if (tid == 0)
                {
                    const float dt_pre =
                        dt_raw[static_cast<size_t>(t) * dt_stride + h] + d_bias;
                    const float dt = dt_pre > 20.0f ? dt_pre : log1pf(expf(dt_pre));
                    sh_dt[par][0] = dt;
                    sh_dt[par][1] = expf(dt * a);
                }
            };
            prefetch(0, 0);
            __syncthreads();
            for (int t = 0; t < T; ++t)
            {
                const int cur = t & 1;
                const int nxt = cur ^ 1;
                if (t + 1 < T)
                    prefetch(t + 1, nxt);
                const float dt = sh_dt[cur][0];
                const float dA = sh_dt[cur][1];
                const float *conv_t = conv_out + static_cast<size_t>(t) * kMambaConvDim;
                const float xv = conv_t[h * kMambaHeadDim + d];
                const float sx = dt * xv;
                float ydot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                {
                    const int n = n0 + i;
                    st[i] = fmaf(st[i], dA, sx * sh_B[cur][n]);
                    ydot = fmaf(st[i], sh_C[cur][n], ydot);
                }
                sh_y[cur][q][d] = ydot;
                __syncthreads();
                if (q == 0)
                {
                    float total = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        total += sh_y[cur][i][d];
                    yraw[static_cast<size_t>(t) * kMambaInner + h * kMambaHeadDim + d] =
                        fmaf(dskip, xv, total);
                }
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                gst[i * kMambaHeadDim] = st[i];
        }

        __global__ void __launch_bounds__(256) mamba_gated_norm_seq_kernel(
            const float *__restrict__ yraw, const float *__restrict__ z, int z_stride,
            const float *__restrict__ w, uint16_t *__restrict__ out_f16, int group_size,
            int groups, float eps)
        {
            const int tok = static_cast<int>(blockIdx.x) / groups;
            const int g = static_cast<int>(blockIdx.x) % groups;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const size_t ybase = static_cast<size_t>(tok) * (group_size * groups) +
                                 static_cast<size_t>(g) * group_size;
            const float *zt = z + static_cast<size_t>(tok) * z_stride +
                              static_cast<size_t>(g) * group_size;
            const float *wr = w + static_cast<size_t>(g) * group_size;
            __shared__ float red[8];
            float ss = 0.0f;
            for (int i = tid; i < group_size; i += 256)
            {
                const float v = yraw[ybase + i] * silu_f(zt[i]);
                ss = fmaf(v, v, ss);
            }
            ss = warp_sum_all(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv_s;
            if (tid == 0)
            {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv_s = rsqrtf(total / static_cast<float>(group_size) + eps);
            }
            __syncthreads();
            for (int i = tid; i < group_size; i += 256)
            {
                const float v = yraw[ybase + i] * silu_f(zt[i]) * inv_s * wr[i];
                out_f16[ybase + i] = f32_to_f16_rn(v);
            }
        }

        // ---------------- attention ----------------
        __global__ void __launch_bounds__(256) attn_write_kv_batch_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            float *__restrict__ k_cache, float *__restrict__ v_cache, int pos0, int T)
        {
            const int64_t total = static_cast<int64_t>(T) * kKvDim;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (idx >= total)
                return;
            const int64_t t = idx / kKvDim;
            const int i = static_cast<int>(idx % kKvDim);
            const size_t dst = static_cast<size_t>(pos0 + t) * kKvDim + i;
            k_cache[dst] = kraw[idx];
            v_cache[dst] = vraw[idx];
        }

        // One block per query token: grid dim3(T, 2 kv groups); 512 threads
        // = 16 warps, one warp per query head sharing that KV head.
        __global__ void __launch_bounds__(512) attn_prefill_nope_kernel(
            const float *__restrict__ q, int q_stride, const float *__restrict__ k_cache,
            const float *__restrict__ v_cache, int pos0, int T, uint16_t *__restrict__ out_f16,
            int out_stride)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int qi = static_cast<int>(blockIdx.x);
            if (qi >= T)
                return;
            const int kv_head = static_cast<int>(blockIdx.y);
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int head = kv_head * 16 + warp;
            const float scale = 0.08838834764831845f;
            const float *qr = q + static_cast<size_t>(qi) * q_stride + head * kAttnHeadDim;
            float qv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                qv[j] = qr[lane + 32 * j] * scale;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m = -INFINITY;
            float l = 0.0f;
            const int last = pos0 + qi;
            const float *kv_base = k_cache + kv_head * kAttnHeadDim;
            const float *vv_base = v_cache + kv_head * kAttnHeadDim;
            for (int t = 0; t <= last; ++t)
            {
                const float *kt = kv_base + static_cast<size_t>(t) * kKvDim;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot = fmaf(qv[j], kt[lane + 32 * j], dot);
                dot = warp_sum_all(dot);
                const float m_new = fmaxf(m, dot);
                const float alpha = expf(m - m_new);
                const float p = expf(dot - m_new);
                l = l * alpha + p;
                const float *vt = vv_base + static_cast<size_t>(t) * kKvDim;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[j] = fmaf(p, vt[lane + 32 * j], acc[j] * alpha);
                m = m_new;
                if ((t & 63) == 63)
                    __syncthreads();
            }
            const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            uint16_t *orow = out_f16 + static_cast<size_t>(qi) * out_stride +
                             head * kAttnHeadDim;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                orow[lane + 32 * j] = f32_to_f16_rn(acc[j] * inv_l);
#else
            (void)q; (void)q_stride; (void)k_cache; (void)v_cache; (void)pos0; (void)T;
            (void)out_f16; (void)out_stride;
#endif
        }

        // ---------------- router batch ----------------
        __global__ void __launch_bounds__(128) router_topk_batch_kernel(
            const float *__restrict__ logits, const float *__restrict__ bias, int n,
            int topk, float scale, int norm_topk, int32_t *__restrict__ ids,
            float *__restrict__ wts, int T)
        {
            const int tok = static_cast<int>(blockIdx.x);
            if (tok >= T)
                return;
            __shared__ float scores[128];
            __shared__ float sel[128];
            const int tid = static_cast<int>(threadIdx.x);
            if (tid < n)
            {
                const float s = sigmoid_f(logits[static_cast<size_t>(tok) * n + tid]);
                scores[tid] = s;
                sel[tid] = s + bias[tid];
            }
            __syncthreads();
            if (tid == 0)
            {
                float chosen_w[16];
                float sum = 0.0f;
                for (int k = 0; k < topk; ++k)
                {
                    float best = -INFINITY;
                    int best_i = 0;
                    for (int e = 0; e < n; ++e)
                    {
                        if (sel[e] > best)
                        {
                            best = sel[e];
                            best_i = e;
                        }
                    }
                    ids[static_cast<size_t>(tok) * topk + k] = best_i;
                    chosen_w[k] = scores[best_i];
                    sum += chosen_w[k];
                    sel[best_i] = -INFINITY;
                }
                const float denom = norm_topk ? (sum + 1e-20f) : 1.0f;
                const float mult = scale / denom;
                for (int k = 0; k < topk; ++k)
                    wts[static_cast<size_t>(tok) * topk + k] = chosen_w[k] * mult;
            }
        }

        __global__ void __launch_bounds__(256) gather_rows_f16_kernel(
            const uint16_t *__restrict__ src, const int32_t *__restrict__ idx,
            uint16_t *__restrict__ dst, int n)
        {
            const int row = static_cast<int>(blockIdx.x);
            const int src_row = idx[row];
            const uint16_t *s = src + static_cast<size_t>(src_row) * n;
            uint16_t *d = dst + static_cast<size_t>(row) * n;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += 256)
                d[i] = s[i];
        }

        __global__ void __launch_bounds__(256) scatter_add_weighted_kernel(
            const float *__restrict__ expert_out, const float *__restrict__ weights,
            const int32_t *__restrict__ tokens, float *__restrict__ out, int n)
        {
            const int row = static_cast<int>(blockIdx.x);
            const float w = weights[row];
            const int tok = tokens[row];
            const float *src = expert_out + static_cast<size_t>(row) * n;
            float *dst = out + static_cast<size_t>(tok) * n;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += 256)
                dst[i] = fmaf(w, src[i], dst[i]);
        }
    } // namespace

    void dequant_to_f16(int quant, const void *src, uint16_t *dst, int64_t n_elements,
                        int device, cudaStream_t stream)
    {
        set_device(device);
        if (quant == 6 || quant == 8)
        {
            const int64_t n_blocks = n_elements / 32;
            const unsigned grid = static_cast<unsigned>((n_blocks + 7) / 8);
            if (quant == 6)
                dequant_q5_0_f16_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(src), dst, n_blocks);
            else
                dequant_q8_0_f16_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(src), dst, n_blocks);
        }
        else if (quant == 12 || quant == 13 || quant == 14)
        {
            if ((n_elements % 256) != 0)
                throw std::invalid_argument("dequant_to_f16: k-quant needs multiple of 256");
            const int64_t n_blocks = n_elements / 256;
            const unsigned grid = static_cast<unsigned>(n_blocks);
            if (quant == 12)
                dequant_q4_k_f16_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(src), dst, n_blocks);
            else if (quant == 13)
                dequant_q5_k_f16_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(src), dst, n_blocks);
            else
                dequant_q6_k_f16_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(src), dst, n_blocks);
        }
        else
            throw std::invalid_argument("dequant_to_f16: unsupported quant type " +
                                        std::to_string(quant));
        check_launch(cudaGetLastError(), "dequant_to_f16", device);
    }

    void rmsnorm_batch(const float *x, const float *w, uint16_t *out_f16, float *out_f32,
                       int rows, int n, float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        rmsnorm_batch_kernel<<<rows, 256, 0, stream>>>(x, w, out_f16, out_f32, n, eps);
        check_launch(cudaGetLastError(), "rmsnorm_batch", device);
    }

    void residual_add_batch(float *h, const float *delta, int rows, int n, int device,
                            cudaStream_t stream)
    {
        const int64_t total = static_cast<int64_t>(rows) * n;
        set_device(device);
        residual_add_batch_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                    stream>>>(h, delta, total);
        check_launch(cudaGetLastError(), "residual_add_batch", device);
    }

    void relu2_f32_to_f16(const float *src, uint16_t *dst, int64_t n, int device,
                          cudaStream_t stream)
    {
        set_device(device);
        relu2_f32_to_f16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            src, dst, n);
        check_launch(cudaGetLastError(), "relu2_f32_to_f16", device);
    }

    void mamba_conv_seq(const float *proj, int proj_stride, int xbc_offset,
                        const float *conv_w, const float *conv_b, float *hist,
                        float *conv_out, int conv_dim, int T, int device,
                        cudaStream_t stream)
    {
        set_device(device);
        if (T <= 0)
            return;
        const int64_t total = static_cast<int64_t>(T) * conv_dim;
        mamba_conv_seq_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                stream>>>(proj, proj_stride, xbc_offset, conv_w, conv_b,
                                          hist, conv_out, conv_dim, T);
        check_launch(cudaGetLastError(), "mamba_conv_seq", device);
        mamba_conv_hist_update_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
            proj, proj_stride, xbc_offset, hist, conv_dim, T);
        check_launch(cudaGetLastError(), "mamba_conv_hist_update", device);
    }

    void mamba_scan_seq(const float *conv_out, const float *dt_raw, int dt_stride,
                        const float *dt_bias, const float *ssm_a, const float *ssm_d,
                        float *state, float *yraw, int T, int device, cudaStream_t stream)
    {
        set_device(device);
        mamba_scan_seq_kernel<<<kMambaHeads, 512, 0, stream>>>(
            conv_out, dt_raw, dt_stride, dt_bias, ssm_a, ssm_d, state, yraw, T);
        check_launch(cudaGetLastError(), "mamba_scan_seq", device);
    }

    void mamba_gated_norm_seq(const float *yraw, const float *z, int z_stride,
                              const float *ssm_norm, uint16_t *out_f16, int T,
                              int group_size, int groups, float eps, int device,
                              cudaStream_t stream)
    {
        set_device(device);
        mamba_gated_norm_seq_kernel<<<T * groups, 256, 0, stream>>>(
            yraw, z, z_stride, ssm_norm, out_f16, group_size, groups, eps);
        check_launch(cudaGetLastError(), "mamba_gated_norm_seq", device);
    }

    void attn_write_kv_batch(const float *kraw, const float *vraw, float *k_cache,
                             float *v_cache, int pos0, int T, int device,
                             cudaStream_t stream)
    {
        const int64_t total = static_cast<int64_t>(T) * kKvDim;
        set_device(device);
        attn_write_kv_batch_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                     stream>>>(kraw, vraw, k_cache, v_cache, pos0, T);
        check_launch(cudaGetLastError(), "attn_write_kv_batch", device);
    }

    void attn_prefill_nope(const float *q, int q_stride, const float *k_cache,
                           const float *v_cache, int pos0, int T, uint16_t *out_f16,
                           int out_stride, int device, cudaStream_t stream)
    {
        set_device(device);
        attn_prefill_nope_kernel<<<dim3(T, 2), 512, 0, stream>>>(
            q, q_stride, k_cache, v_cache, pos0, T, out_f16, out_stride);
        check_launch(cudaGetLastError(), "attn_prefill_nope", device);
    }

    void router_topk_batch(const float *logits, const float *bias, int n, int topk,
                           float scale, int norm_topk, int32_t *ids, float *wts, int T,
                           int device, cudaStream_t stream)
    {
        set_device(device);
        router_topk_batch_kernel<<<T, 128, 0, stream>>>(logits, bias, n, topk, scale,
                                                        norm_topk, ids, wts, T);
        check_launch(cudaGetLastError(), "router_topk_batch", device);
    }

    void gather_rows_f16(const uint16_t *src, const int32_t *idx, uint16_t *dst, int m,
                         int n, int device, cudaStream_t stream)
    {
        set_device(device);
        gather_rows_f16_kernel<<<m, 256, 0, stream>>>(src, idx, dst, n);
        check_launch(cudaGetLastError(), "gather_rows_f16", device);
    }

    void scatter_add_weighted(const float *expert_out, const float *weights,
                              const int32_t *tokens, float *out, int m, int n, int device,
                              cudaStream_t stream)
    {
        set_device(device);
        scatter_add_weighted_kernel<<<m, 256, 0, stream>>>(expert_out, weights, tokens, out,
                                                           n);
        check_launch(cudaGetLastError(), "scatter_add_weighted", device);
    }
} // namespace lajilao::models::cascade3::kernels
