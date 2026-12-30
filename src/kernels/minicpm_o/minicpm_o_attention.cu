// MiniCPM-o 5.5 Thinker full-attention kernels: Q/K norm, partial RoPE, GQA
// attention with output sigmoid gate (head_dim 256, 16 Q heads, 2 KV heads).
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "minicpm_o_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        __global__ void fill_rope_inv_freq_kernel(float *__restrict__ inv_freq, int rope_dim,
                                                  float theta)
        {
            const int i = static_cast<int>(threadIdx.x);
            if (i < rope_dim / 2)
            {
                const float exponent = -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim);
                inv_freq[i] = powf(theta, exponent);
            }
        }

        // q_proj produces per-head [q(256), gate(256)] interleaved blocks.
        __global__ void __launch_bounds__(256) attn_q_prepare_kernel(
            const float *__restrict__ qraw, const float *__restrict__ q_norm_w,
            const float *__restrict__ inv_freq, int pos, float *__restrict__ q_out,
            float *__restrict__ gate_sig, float eps)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float red[8];
            __shared__ float norm_s[kHeadDim];

            const float *raw = qraw + h * (2 * kHeadDim);
            const float qv = raw[d];
            float ss = warp_sum_all(qv * qv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (d == 0)
            {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                red[0] = rsqrtf(t / static_cast<float>(kHeadDim) + eps);
            }
            __syncthreads();
            norm_s[d] = qv * red[0] * q_norm_w[d];
            gate_sig[h * kHeadDim + d] = 1.0f / (1.0f + expf(-raw[kHeadDim + d]));
            __syncthreads();

            if (d < kRopeDim / 2)
            {
                const float c = cosf(static_cast<float>(pos) * inv_freq[d]);
                const float s = sinf(static_cast<float>(pos) * inv_freq[d]);
                const float a = norm_s[d];
                const float b = norm_s[d + kRopeDim / 2];
                q_out[h * kHeadDim + d] = a * c - b * s;
                q_out[h * kHeadDim + d + kRopeDim / 2] = b * c + a * s;
            }
            else if (d >= kRopeDim)
            {
                q_out[h * kHeadDim + d] = norm_s[d];
            }
        }

        __global__ void __launch_bounds__(256) attn_kv_prepare_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            const float *__restrict__ k_norm_w, const float *__restrict__ inv_freq, int pos,
            float *__restrict__ k_cache, float *__restrict__ v_cache, float eps)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float red[8];
            __shared__ float norm_s[kHeadDim];

            const float kv = kraw[h * kHeadDim + d];
            float ss = warp_sum_all(kv * kv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (d == 0)
            {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                red[0] = rsqrtf(t / static_cast<float>(kHeadDim) + eps);
            }
            __syncthreads();
            norm_s[d] = kv * red[0] * k_norm_w[d];
            __syncthreads();

            const size_t cache_base = static_cast<size_t>(pos) * kKvHeads * kHeadDim +
                                      static_cast<size_t>(h) * kHeadDim;
            if (d < kRopeDim / 2)
            {
                const float c = cosf(static_cast<float>(pos) * inv_freq[d]);
                const float s = sinf(static_cast<float>(pos) * inv_freq[d]);
                const float a = norm_s[d];
                const float b = norm_s[d + kRopeDim / 2];
                k_cache[cache_base + d] = a * c - b * s;
                k_cache[cache_base + d + kRopeDim / 2] = b * c + a * s;
            }
            else if (d >= kRopeDim)
            {
                k_cache[cache_base + d] = norm_s[d];
            }
            v_cache[cache_base + d] = vraw[h * kHeadDim + d];
        }

        // One warp per Q head. Lane owns 8 consecutive dims of the 256-dim head.
        __global__ void __launch_bounds__(32) attn_attend_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const float *__restrict__ k_cache, const float *__restrict__ v_cache, int pos,
            float *__restrict__ out)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int lane = static_cast<int>(threadIdx.x);
            const int kvh = h / (kHeads / kKvHeads);
            const int d0 = lane * 8;
            float qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qv[i] = q[h * kHeadDim + d0 + i];

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m = -INFINITY;
            float l = 0.0f;
            const int n_keys = pos + 1;
            for (int p = 0; p < n_keys; ++p)
            {
                const size_t base = static_cast<size_t>(p) * kKvHeads * kHeadDim +
                                    static_cast<size_t>(kvh) * kHeadDim;
                const float *kp = k_cache + base;
                const float *vp = v_cache + base;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    dot = fmaf(qv[i], kp[d0 + i], dot);
                dot = warp_sum_all(dot) * 0.0625f; // 1/sqrt(256)
                const float m_new = fmaxf(m, dot);
                const float alpha = expf(m - m_new);
                const float pval = expf(dot - m_new);
                l = l * alpha + pval;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[i] = acc[i] * alpha + pval * vp[d0 + i];
                m = m_new;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int idx = h * kHeadDim + d0 + i;
                out[idx] = acc[i] * inv_l * gate_sig[idx];
            }
        }

        __global__ void __launch_bounds__(256) attn_q_prepare_tp_kernel(
            const float *__restrict__ qraw, const float *__restrict__ q_norm_w,
            const float *__restrict__ inv_freq, const int32_t *__restrict__ pos_dev,
            float *__restrict__ q_out, float *__restrict__ gate_sig, float eps)
        {
            const int pos = *pos_dev;
            const int h = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float red[8];
            __shared__ float norm_s[kHeadDim];
            const float *raw = qraw + h * (2 * kHeadDim);
            const float qv = raw[d];
            float ss = warp_sum_all(qv * qv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (d == 0)
            {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                red[0] = rsqrtf(t / static_cast<float>(kHeadDim) + eps);
            }
            __syncthreads();
            norm_s[d] = qv * red[0] * q_norm_w[d];
            gate_sig[h * kHeadDim + d] = 1.0f / (1.0f + expf(-raw[kHeadDim + d]));
            __syncthreads();
            if (d < kRopeDim / 2)
            {
                const float c = cosf(static_cast<float>(pos) * inv_freq[d]);
                const float s = sinf(static_cast<float>(pos) * inv_freq[d]);
                const float a = norm_s[d];
                const float b = norm_s[d + kRopeDim / 2];
                q_out[h * kHeadDim + d] = a * c - b * s;
                q_out[h * kHeadDim + d + kRopeDim / 2] = b * c + a * s;
            }
            else if (d >= kRopeDim)
            {
                q_out[h * kHeadDim + d] = norm_s[d];
            }
        }

        __global__ void __launch_bounds__(256) attn_kv_prepare_tp_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            const float *__restrict__ k_norm_w, const float *__restrict__ inv_freq,
            const int32_t *__restrict__ pos_dev, float *__restrict__ k_cache,
            float *__restrict__ v_cache, float eps)
        {
            const int pos = *pos_dev;
            const int d = static_cast<int>(threadIdx.x);
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float red[8];
            __shared__ float norm_s[kHeadDim];
            const float kv = kraw[d];
            float ss = warp_sum_all(kv * kv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (d == 0)
            {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                red[0] = rsqrtf(t / static_cast<float>(kHeadDim) + eps);
            }
            __syncthreads();
            norm_s[d] = kv * red[0] * k_norm_w[d];
            __syncthreads();
            const size_t base = static_cast<size_t>(pos) * kHeadDim;
            if (d < kRopeDim / 2)
            {
                const float c = cosf(static_cast<float>(pos) * inv_freq[d]);
                const float s = sinf(static_cast<float>(pos) * inv_freq[d]);
                const float a = norm_s[d];
                const float b = norm_s[d + kRopeDim / 2];
                k_cache[base + d] = a * c - b * s;
                k_cache[base + d + kRopeDim / 2] = b * c + a * s;
            }
            else if (d >= kRopeDim)
            {
                k_cache[base + d] = norm_s[d];
            }
            v_cache[base + d] = vraw[d];
        }

        __global__ void __launch_bounds__(32) attn_attend_tp_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const float *__restrict__ k_cache, const float *__restrict__ v_cache,
            const int32_t *__restrict__ pos_dev, float *__restrict__ out)
        {
            const int pos = *pos_dev;
            const int h = static_cast<int>(blockIdx.x);
            const int lane = static_cast<int>(threadIdx.x);
            const int d0 = lane * 8;
            float qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qv[i] = q[h * kHeadDim + d0 + i];
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m = -INFINITY;
            float l = 0.0f;
            const int n_keys = pos + 1;
            for (int p = 0; p < n_keys; ++p)
            {
                const size_t base = static_cast<size_t>(p) * kHeadDim;
                const float *kp = k_cache + base;
                const float *vp = v_cache + base;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    dot = fmaf(qv[i], kp[d0 + i], dot);
                dot = warp_sum_all(dot) * 0.0625f;
                const float m_new = fmaxf(m, dot);
                const float alpha = expf(m - m_new);
                const float pval = expf(dot - m_new);
                l = l * alpha + pval;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[i] = acc[i] * alpha + pval * vp[d0 + i];
                m = m_new;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int idx = h * kHeadDim + d0 + i;
                out[idx] = acc[i] * inv_l * gate_sig[idx];
            }
        }
    } // namespace

    void fill_rope_inv_freq(float *inv_freq, int rope_dim, float theta, int device,
                            cudaStream_t stream)
    {
        set_device(device);
        fill_rope_inv_freq_kernel<<<1, 64, 0, stream>>>(inv_freq, rope_dim, theta);
        check_launch(cudaGetLastError(), "fill_rope_inv_freq", device);
    }

    void attn_q_prepare(const float *qraw, const float *q_norm_w, const float *inv_freq,
                        int pos, float *q_out, float *gate_sig, float eps, int device,
                        cudaStream_t stream)
    {
        set_device(device);
        attn_q_prepare_kernel<<<kHeads, kHeadDim, 0, stream>>>(qraw, q_norm_w, inv_freq, pos,
                                                               q_out, gate_sig, eps);
        check_launch(cudaGetLastError(), "attn_q_prepare", device);
    }

    void attn_kv_prepare(const float *kraw, const float *vraw, const float *k_norm_w,
                         const float *inv_freq, int pos, float *k_cache, float *v_cache,
                         float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        attn_kv_prepare_kernel<<<kKvHeads, kHeadDim, 0, stream>>>(
            kraw, vraw, k_norm_w, inv_freq, pos, k_cache, v_cache, eps);
        check_launch(cudaGetLastError(), "attn_kv_prepare", device);
    }

    void attn_attend(const float *q, const float *gate_sig, const float *k_cache,
                     const float *v_cache, int pos, float *out, int device,
                     cudaStream_t stream)
    {
        set_device(device);
        attn_attend_kernel<<<kHeads, 32, 0, stream>>>(q, gate_sig, k_cache, v_cache, pos, out);
        check_launch(cudaGetLastError(), "attn_attend", device);
    }


    void attn_q_prepare_tp(const float *qraw, const float *q_norm_w, const float *inv_freq,
                           const int32_t *pos_dev, float *q_out, float *gate_sig, float eps,
                           int device, cudaStream_t stream)
    {
        set_device(device);
        attn_q_prepare_tp_kernel<<<8, kHeadDim, 0, stream>>>(qraw, q_norm_w, inv_freq, pos_dev,
                                                             q_out, gate_sig, eps);
        check_launch(cudaGetLastError(), "attn_q_prepare_tp", device);
    }

    void attn_kv_prepare_tp(const float *kraw, const float *vraw, const float *k_norm_w,
                            const float *inv_freq, const int32_t *pos_dev, float *k_cache,
                            float *v_cache, float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        attn_kv_prepare_tp_kernel<<<1, kHeadDim, 0, stream>>>(
            kraw, vraw, k_norm_w, inv_freq, pos_dev, k_cache, v_cache, eps);
        check_launch(cudaGetLastError(), "attn_kv_prepare_tp", device);
    }

    void attn_attend_tp(const float *q, const float *gate_sig, const float *k_cache,
                        const float *v_cache, const int32_t *pos_dev, float *out, int device,
                        cudaStream_t stream)
    {
        set_device(device);
        attn_attend_tp_kernel<<<8, 32, 0, stream>>>(q, gate_sig, k_cache, v_cache, pos_dev, out);
        check_launch(cudaGetLastError(), "attn_attend_tp", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
