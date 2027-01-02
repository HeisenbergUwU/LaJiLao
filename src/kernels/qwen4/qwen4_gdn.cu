// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- GDN ----------------
        __global__ void gdn_conv_kernel(const float *__restrict__ qkv,
                                        const float *__restrict__ conv_w,
                                        float *__restrict__ hist, float *__restrict__ conv_out)
        {
            const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (c >= 8192)
                return;
            const float h0 = hist[c];
            const float h1 = hist[8192 + c];
            const float h2 = hist[16384 + c];
            const float *w = conv_w + c * 4;
            const float x = qkv[c];
            const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            conv_out[c] = acc * sigmoidf_dev(acc);
            hist[c] = h1;
            hist[8192 + c] = h2;
            hist[16384 + c] = x;
        }

        // L2 norm per q/k head (16 heads x 128); conv_out has silu applied.
        __global__ void gdn_prepare_kernel(const float *__restrict__ conv_out,
                                           float *__restrict__ qn, float *__restrict__ kn,
                                           int k_off)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            __shared__ float red[4];
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float qv = conv_out[h * 128 + tid];
            float kv = conv_out[k_off + h * 128 + tid];
            float qs = warp_sum(qv * qv);
            float ks = warp_sum(kv * kv);
            if (lane == 0)
            {
                red[warp] = qs;
            }
            __syncthreads();
            __shared__ float qsum, ksum;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 4; ++i)
                    t += red[i];
                qsum = t;
            }
            __syncthreads();
            if (lane == 0)
                red[warp] = ks;
            __syncthreads();
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 4; ++i)
                    t += red[i];
                ksum = t;
            }
            __syncthreads();
            qn[h * 128 + tid] = qv * rsqrtf(qsum + 1e-6f);
            kn[h * 128 + tid] = kv * rsqrtf(ksum + 1e-6f);
        }

        // GDN recurrence: one block per (value head h, 16-column group).
        // block = 128 threads = 4 warps, each warp processes 4 columns x 8 lanes;
        // each lane owns 16 rows of each state column.
        __global__ void __launch_bounds__(128) gdn_step_kernel(
            const float *__restrict__ qn, const float *__restrict__ kn,
            const float *__restrict__ conv_out, const float *__restrict__ z,
            const float *__restrict__ ssm_a, const float *__restrict__ dt_bias,
            const float *__restrict__ ssm_norm, const float *__restrict__ beta_raw,
            const float *__restrict__ alpha_raw, float *__restrict__ state,
            float *__restrict__ out_o)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int h = static_cast<int>(blockIdx.x);
            const int col_group = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int col_in_warp = lane >> 3; // 0..3
            const int lane_in_col = lane & 7;  // 0..7
            const int col = col_group * 16 + warp * 4 + col_in_warp;
            if (col >= 128)
                return;
            const int khead = h % 16;
            const float beta = sigmoidf_dev(beta_raw[h]);
            const float alpha = alpha_raw[h];
            const float sp = (alpha + dt_bias[h] > 20.0f)
                                 ? (alpha + dt_bias[h])
                                 : log1pf(expf(alpha + dt_bias[h]));
            const float decay = expf(ssm_a[h] * sp);

            float *st = state + static_cast<size_t>(h) * 128u * 128u +
                        static_cast<size_t>(col) * 128u;
            const float *qrow = qn + khead * 128;
            const float *krow = kn + khead * 128;
            float s[16];
#pragma unroll
            for (int r = 0; r < 16; ++r)
                s[r] = st[r * 8 + lane_in_col];

            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int i = r * 8 + lane_in_col;
                kv = fmaf(s[r], krow[i], kv);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                kv += __shfl_xor_sync(0xffffffffu, kv, off, 8);
            const float vval = conv_out[4096 + h * 128 + col];
            const float delta = (vval - decay * kv) * beta;
            float attn = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int i = r * 8 + lane_in_col;
                s[r] = decay * s[r] + krow[i] * delta;
                attn = fmaf(s[r], qrow[i], attn);
                st[r * 8 + lane_in_col] = s[r];
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                attn += __shfl_xor_sync(0xffffffffu, attn, off, 8);
            if (lane_in_col == 0)
                out_o[h * 128 + col] = attn * 0.08838834764831845f; // 1/sqrt(128)
#else
            (void)qn; (void)kn; (void)conv_out; (void)z; (void)ssm_a; (void)dt_bias;
            (void)ssm_norm; (void)beta_raw; (void)alpha_raw; (void)state; (void)out_o;
#endif
        }

        // Gated RMSNorm over each value head (128 values, plain gamma) * sigmoid(z),
        // then Q8_1 quantize (4 blocks per head -> 128 blocks total).
        __global__ void gdn_norm_quant_kernel(const float *__restrict__ o,
                                              const float *__restrict__ z,
                                              const float *__restrict__ ssm_norm,
                                              int8_t *__restrict__ out_q,
                                              uint16_t *__restrict__ out_d)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float buf[128];
            __shared__ float red[4];
            float v = o[h * 128 + tid];
            float ss = warp_sum(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 4; ++i)
                    t += red[i];
                inv = rsqrtf(t / 128.0f + 1e-6f);
            }
            __syncthreads();
            v = v * inv * ssm_norm[tid] * sigmoidf_dev(z[h * 128 + tid]);
            buf[tid] = v;
            __syncthreads();
            write_split_block_from_warp(buf[warp * 32 + lane], lane,
                                        out_q + h * 128 + warp * 32, out_d + h * 4 + warp);
        }

        // TP GDN conv: local channels 4096 = q(8 heads) + k(8 heads) + v(16 heads).
        __global__ void gdn_conv_tp_kernel(const float *__restrict__ qkv,
                                           const float *__restrict__ conv_w,
                                           float *__restrict__ hist, float *__restrict__ conv_out,
                                           float *__restrict__ qn, float *__restrict__ kn,
                                           int rank)
        {
            const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (c >= 4096)
                return;
            const float h0 = hist[c];
            const float h1 = hist[4096 + c];
            const float h2 = hist[8192 + c];
            int wch;
            if (c < 1024)
                wch = rank * 1024 + c;
            else if (c < 2048)
                wch = 2048 + rank * 1024 + (c - 1024);
            else
            {
                const int h = (c - 2048) / 128;
                const int d = (c - 2048) % 128;
                const int g = h + rank * 8 + (h >= 8 ? 8 : 0);
                wch = 4096 + g * 128 + d;
            }
            const float *w = conv_w + wch * 4;
            const float x = qkv[c];
            const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const float val = acc * sigmoidf_dev(acc);
            conv_out[c] = val;
            hist[c] = h1;
            hist[4096 + c] = h2;
            hist[8192 + c] = x;
            if (blockIdx.x < 8)
            {
                __shared__ float red[8];
                __shared__ float invs[2];
                const int tid = static_cast<int>(threadIdx.x);
                const int lane = tid & 31;
                const int warp = tid >> 5;
                float ss = warp_sum(val * val);
                if (lane == 0)
                    red[warp] = ss;
                __syncthreads();
                if (tid == 0)
                {
                    const float t = red[0] + red[1] + red[2] + red[3];
                    invs[0] = rsqrtf(t + 1e-6f);
                }
                if (tid == 128)
                {
                    const float t = red[4] + red[5] + red[6] + red[7];
                    invs[1] = rsqrtf(t + 1e-6f);
                }
                __syncthreads();
                const int g = tid >> 7;
                const int di = tid & 127;
                const float nv = val * invs[g];
                if (blockIdx.x < 4)
                {
                    const int h = static_cast<int>(blockIdx.x) * 2 + g;
                    qn[h * 128 + di] = nv;
                }
                else
                {
                    const int h = (static_cast<int>(blockIdx.x) - 4) * 2 + g;
                    kn[h * 128 + di] = nv;
                }
            }
        }

        __global__ void __launch_bounds__(128) gdn_step_tp_kernel(
            const float *__restrict__ qn, const float *__restrict__ kn,
            const float *__restrict__ conv_out, const float *__restrict__ z,
            const float *__restrict__ ssm_a, const float *__restrict__ dt_bias,
            const float *__restrict__ ssm_norm, const float *__restrict__ beta_raw,
            const float *__restrict__ alpha_raw, float *__restrict__ state,
            float *__restrict__ out_o, int rank)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int h = static_cast<int>(blockIdx.x);
            const int col_group = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int col_in_warp = lane >> 3;
            const int lane_in_col = lane & 7;
            const int col = col_group * 16 + warp * 4 + col_in_warp;
            if (col >= 128)
                return;
            const int hg = h + rank * 8 + (h >= 8 ? 8 : 0);
            const int kh = h & 7;
            const float beta = sigmoidf_dev(beta_raw[hg]);
            const float alpha = alpha_raw[hg];
            const float av = alpha + dt_bias[hg];
            const float sp = (av > 20.0f) ? av : log1pf(expf(av));
            const float decay = expf(ssm_a[hg] * sp);
            float *st = state + static_cast<size_t>(h) * 128u * 128u +
                        static_cast<size_t>(col) * 128u;
            const float *qrow = qn + kh * 128;
            const float *krow = kn + kh * 128;
            float s[16];
#pragma unroll
            for (int r = 0; r < 16; ++r)
                s[r] = st[r * 8 + lane_in_col];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int i = r * 8 + lane_in_col;
                kv = fmaf(s[r], krow[i], kv);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                kv += __shfl_xor_sync(0xffffffffu, kv, off, 8);
            const float vval = conv_out[2048 + h * 128 + col];
            const float delta = (vval - decay * kv) * beta;
            float attn = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r)
            {
                const int i = r * 8 + lane_in_col;
                s[r] = decay * s[r] + krow[i] * delta;
                attn = fmaf(s[r], qrow[i], attn);
                st[r * 8 + lane_in_col] = s[r];
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                attn += __shfl_xor_sync(0xffffffffu, attn, off, 8);
            if (lane_in_col == 0)
                out_o[h * 128 + col] = attn * 0.08838834764831845f;
            (void)z; (void)ssm_norm;
#else
            (void)qn; (void)kn; (void)conv_out; (void)z; (void)ssm_a; (void)dt_bias;
            (void)ssm_norm; (void)beta_raw; (void)alpha_raw; (void)state; (void)out_o; (void)rank;
#endif
        }

        __global__ void gdn_conv_tp_batch_kernel(
            const float *__restrict__ qkvz, const float *__restrict__ conv_w,
            float *__restrict__ hist, float *__restrict__ conv_out, float *__restrict__ qn,
            float *__restrict__ kn, int rank, int T)
        {
            constexpr int kTile = 32;
            const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (c >= 4096)
                return;
            const int t0 = static_cast<int>(blockIdx.y) * kTile;
            if (t0 >= T)
                return;
            int wch;
            if (c < 1024)
                wch = rank * 1024 + c;
            else if (c < 2048)
                wch = 2048 + rank * 1024 + (c - 1024);
            else
            {
                const int h = (c - 2048) / 128;
                const int d = (c - 2048) % 128;
                const int g = h + rank * 8 + (h >= 8 ? 8 : 0);
                wch = 4096 + g * 128 + d;
            }
            const float *w = conv_w + wch * 4;
            float h0, h1, h2;
            if (t0 >= 3)
            {
                h0 = qkvz[static_cast<size_t>(t0 - 3) * 6208 + c];
                h1 = qkvz[static_cast<size_t>(t0 - 2) * 6208 + c];
                h2 = qkvz[static_cast<size_t>(t0 - 1) * 6208 + c];
            }
            else
            {
                const int p0 = t0 - 3, p1 = t0 - 2, p2 = t0 - 1;
                h0 = (p0 < 0) ? hist[static_cast<size_t>(p0 + 3) * 4096 + c]
                              : qkvz[static_cast<size_t>(p0) * 6208 + c];
                h1 = (p1 < 0) ? hist[static_cast<size_t>(p1 + 3) * 4096 + c]
                              : qkvz[static_cast<size_t>(p1) * 6208 + c];
                h2 = (p2 < 0) ? hist[static_cast<size_t>(p2 + 3) * 4096 + c]
                              : qkvz[static_cast<size_t>(p2) * 6208 + c];
            }
            const int t1 = min(T, t0 + kTile);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (c < 2048)
            {
                __shared__ float red[2][8];
                const int rb = (warp >> 2) * 4;
                for (int t = t0; t < t1; ++t)
                {
                    const float x = qkvz[static_cast<size_t>(t) * 6208 + c];
                    const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
                    const float val = acc * sigmoidf_dev(acc);
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                    const float ss = warp_sum(val * val);
                    if (lane == 0)
                        red[t & 1][warp] = ss;
                    __syncthreads();
                    const float *r = &red[t & 1][0];
                    const float sum = r[rb] + r[rb + 1] + r[rb + 2] + r[rb + 3];
                    const float inv = rsqrtf(sum + 1e-6f);
                    const float out = val * inv;
                    if (c < 1024)
                        qn[static_cast<size_t>(t) * 1024 + c] = out;
                    else
                        kn[static_cast<size_t>(t) * 1024 + (c - 1024)] = out;
                }
            }
            else
            {
                for (int t = t0; t < t1; ++t)
                {
                    const float x = qkvz[static_cast<size_t>(t) * 6208 + c];
                    const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
                    conv_out[static_cast<size_t>(t) * 4096 + c] = acc * sigmoidf_dev(acc);
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                }
            }
            if (t1 >= T)
            {
                hist[c] = h0;
                hist[4096 + c] = h1;
                hist[8192 + c] = h2;
            }
        }

        __global__ void gdn_prepare_tp_batch_kernel(
            const float *__restrict__ conv_out, float *__restrict__ qn, float *__restrict__ kn,
            int T)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const int is_k = static_cast<int>(blockIdx.z);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[4];
            const size_t base = static_cast<size_t>(t) * 4096 + (is_k ? 1024 : 0) + h * 128;
            const float v = conv_out[base + tid];
            float ss = warp_sum(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            const float sum = red[0] + red[1] + red[2] + red[3];
            const float inv = rsqrtf(sum + 1e-6f);
            float *dst = (is_k ? kn : qn) + static_cast<size_t>(t) * 1024 + h * 128;
            dst[tid] = v * inv;
        }

        __global__ void __launch_bounds__(256) gdn_step_tp_batchf2_kernel(
            const float *__restrict__ qn, const float *__restrict__ kn,
            const float *__restrict__ conv_out, const float *__restrict__ qkvz,
            const float *__restrict__ ssm_a, const float *__restrict__ dt_bias,
            float *__restrict__ state, float *__restrict__ out_o, int rank, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int h = static_cast<int>(blockIdx.x);
            const int col_group = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int col_in_warp = lane >> 4;
            const int lane_in_col = lane & 15;
            const int col = col_group * 16 + warp * 2 + col_in_warp;
            if (col >= 128)
                return;
            const int hg = h + rank * 8 + (h >= 8 ? 8 : 0);
            const int kh = h & 7;
            constexpr int kStepTile = 1024;
            __shared__ __align__(8) float2 s_bd[kStepTile];
            float *st = state + static_cast<size_t>(h) * 128u * 128u +
                        static_cast<size_t>(col) * 128u;
            float s[8];
            {
                const float4 v0 = *reinterpret_cast<const float4 *>(st + lane_in_col * 4);
                const float4 v1 = *reinterpret_cast<const float4 *>(st + 64 + lane_in_col * 4);
                s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
                s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
            }
            for (int t0 = 0; t0 < T; t0 += kStepTile)
            {
                const int tcnt = min(kStepTile, T - t0);
                for (int t = static_cast<int>(threadIdx.x); t < tcnt; t += 256)
                {
                    const int gt = t0 + t;
                    const float beta =
                        sigmoidf_dev(qkvz[static_cast<size_t>(gt) * 6208 + 6144 + hg]);
                    const float alpha = qkvz[static_cast<size_t>(gt) * 6208 + 6176 + hg];
                    const float av = alpha + dt_bias[hg];
                    const float sp = (av > 20.0f) ? av : log1pf(expf(av));
                    s_bd[t] = make_float2(beta, expf(ssm_a[hg] * sp));
                }
                __syncthreads();
#pragma unroll 4
                for (int t = 0; t < tcnt; ++t)
                {
                    const int gt = t0 + t;
                    const float2 bd = s_bd[t];
                    const float beta = bd.x;
                    const float decay = bd.y;
                    const float *qrow = qn + static_cast<size_t>(gt) * 1024 + kh * 128;
                    const float *krow = kn + static_cast<size_t>(gt) * 1024 + kh * 128;
                    float kk[8], qq[8];
                    {
                        const int i0 = lane_in_col * 4;
                        const float4 k0 = *reinterpret_cast<const float4 *>(krow + i0);
                        const float4 k1 = *reinterpret_cast<const float4 *>(krow + 64 + i0);
                        const float4 q0 = *reinterpret_cast<const float4 *>(qrow + i0);
                        const float4 q1 = *reinterpret_cast<const float4 *>(qrow + 64 + i0);
                        kk[0] = k0.x; kk[1] = k0.y; kk[2] = k0.z; kk[3] = k0.w;
                        kk[4] = k1.x; kk[5] = k1.y; kk[6] = k1.z; kk[7] = k1.w;
                        qq[0] = q0.x; qq[1] = q0.y; qq[2] = q0.z; qq[3] = q0.w;
                        qq[4] = q1.x; qq[5] = q1.y; qq[6] = q1.z; qq[7] = q1.w;
                    }
                    float kv = 0.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        kv = fmaf(s[r], kk[r], kv);
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1)
                        kv += __shfl_xor_sync(0xffffffffu, kv, off, 16);
                    const float vval =
                        conv_out[static_cast<size_t>(gt) * 4096 + 2048 + h * 128 + col];
                    const float delta = (vval - decay * kv) * beta;
                    float attn = 0.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        s[r] = decay * s[r] + kk[r] * delta;
                        attn = fmaf(s[r], qq[r], attn);
                    }
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1)
                        attn += __shfl_xor_sync(0xffffffffu, attn, off, 16);
                    if (lane_in_col == 0)
                        out_o[static_cast<size_t>(gt) * 2048 + h * 128 + col] =
                            attn * 0.08838834764831845f;
                }
                __syncthreads();
            }
            *reinterpret_cast<float4 *>(st + lane_in_col * 4) =
                make_float4(s[0], s[1], s[2], s[3]);
            *reinterpret_cast<float4 *>(st + 64 + lane_in_col * 4) =
                make_float4(s[4], s[5], s[6], s[7]);
#else
            (void)qn; (void)kn; (void)conv_out; (void)qkvz; (void)ssm_a; (void)dt_bias;
            (void)state; (void)out_o; (void)rank; (void)T;
#endif
        }

        __global__ void gdn_norm_quant_batch_kernel(
            const float *__restrict__ o, const float *__restrict__ qkvz,
            const float *__restrict__ ssm_norm, int8_t *__restrict__ out_q,
            uint16_t *__restrict__ out_d, int T)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[4];
            float v = o[static_cast<size_t>(t) * 2048 + h * 128 + tid];
            float ss = warp_sum(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            const float sum = red[0] + red[1] + red[2] + red[3];
            const float inv = rsqrtf(sum / 128.0f + 1e-6f);
            const float z = qkvz[static_cast<size_t>(t) * 6208 + 4096 + h * 128 + tid];
            v = v * inv * ssm_norm[tid] * sigmoidf_dev(z);
            write_split_block_from_warp(
                v, lane,
                out_q + static_cast<size_t>(t) * 2048 + h * 128 + warp * 32,
                out_d + static_cast<size_t>(t) * 64 + h * 4 + warp);
        }

    } // namespace

    void gdn_conv(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                  int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_conv");
        gdn_conv_kernel<<<32, 256, 0, stream>>>(qkv, conv_w, hist, conv_out);
        QWEN4_CHECK(cudaGetLastError(), "gdn_conv launch", device);
    }

    void gdn_conv_tp(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                     float *qn, float *kn, int rank, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_conv_tp");
        gdn_conv_tp_kernel<<<16, 256, 0, stream>>>(qkv, conv_w, hist, conv_out, qn, kn, rank);
        QWEN4_CHECK(cudaGetLastError(), "gdn_conv_tp launch", device);
    }

    void gdn_prepare(const float *conv_out, float *qn, float *kn, int device,
                     cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_prepare");
        gdn_prepare_kernel<<<16, 128, 0, stream>>>(conv_out, qn, kn, 2048);
        QWEN4_CHECK(cudaGetLastError(), "gdn_prepare launch", device);
    }

    void gdn_prepare_tp(const float *conv_out, float *qn, float *kn, int device,
                        cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_prepare_tp");
        // 8 q/k heads: q at 0..1023, k at 1024..2047.
        gdn_prepare_kernel<<<8, 128, 0, stream>>>(conv_out, qn, kn, 1024);
        QWEN4_CHECK(cudaGetLastError(), "gdn_prepare_tp launch", device);
    }

    void gdn_step(const float *qn, const float *kn, const float *conv_out,
                  const float *z, const float *ssm_a, const float *dt_bias,
                  const float *ssm_norm, const float *beta, const float *alpha,
                  float *state, float *tmp_o, int8_t *out_q, uint16_t *out_d, int device,
                  cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_step");
        gdn_step_kernel<<<dim3(32, 8), 128, 0, stream>>>(
            qn, kn, conv_out, z, ssm_a, dt_bias, ssm_norm, beta, alpha, state, tmp_o);
        QWEN4_CHECK(cudaGetLastError(), "gdn_step recurrence launch", device);
        gdn_norm_quant_kernel<<<32, 128, 0, stream>>>(tmp_o, z, ssm_norm, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "gdn_step norm launch", device);
    }

    void gdn_step_tp(const float *qn, const float *kn, const float *conv_out,
                     const float *z, const float *ssm_a, const float *dt_bias,
                     const float *ssm_norm, const float *beta, const float *alpha,
                     float *state, float *tmp_o, int8_t *out_q, uint16_t *out_d, int rank,
                     int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_step_tp");
        gdn_step_tp_kernel<<<dim3(16, 8), 128, 0, stream>>>(
            qn, kn, conv_out, z, ssm_a, dt_bias, ssm_norm, beta, alpha, state, tmp_o, rank);
        QWEN4_CHECK(cudaGetLastError(), "gdn_step_tp recurrence launch", device);
        gdn_norm_quant_kernel<<<16, 128, 0, stream>>>(tmp_o, z, ssm_norm, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "gdn_step_tp norm launch", device);
    }

    void gdn_conv_tp_batch(const float *qkvz, const float *conv_w, float *hist,
                           float *conv_out, float *qn, float *kn, int rank, int T, int device,
                           cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_conv_tp_batch");
        const dim3 gconv_grid(16, static_cast<unsigned>((T + 31) / 32));
        gdn_conv_tp_batch_kernel<<<gconv_grid, 256, 0, stream>>>(qkvz, conv_w, hist, conv_out,
                                                                  qn, kn, rank, T);
        QWEN4_CHECK(cudaGetLastError(), "gdn_conv_tp_batch launch", device);
    }

    void gdn_step_tp_batch(const float *qn, const float *kn, const float *conv_out,
                           const float *qkvz, const float *ssm_a, const float *dt_bias,
                           float *state, float *out_o, int rank, int T, int device,
                           cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_step_tp_batch");
        gdn_step_tp_batchf2_kernel<<<dim3(16, 8), 256, 0, stream>>>(
            qn, kn, conv_out, qkvz, ssm_a, dt_bias, state, out_o, rank, T);
        QWEN4_CHECK(cudaGetLastError(), "gdn_step_tp_batch launch", device);
    }

    void gdn_norm_quant_batch(const float *o, const float *qkvz, const float *ssm_norm,
                              int8_t *out_q, uint16_t *out_d, int T, int device,
                              cudaStream_t stream)
    {
        DeviceGuard guard(device, "gdn_norm_quant_batch");
        gdn_norm_quant_batch_kernel<<<dim3(16, T), 128, 0, stream>>>(o, qkvz, ssm_norm, out_q,
                                                                     out_d, T);
        QWEN4_CHECK(cudaGetLastError(), "gdn_norm_quant_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
