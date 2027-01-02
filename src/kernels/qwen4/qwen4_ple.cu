// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- PLE ----------------
        // s[c] = dot(norm(key_c), norm(h_c)) / sqrt(2048)
        __global__ void ple_scores_kernel(const float *__restrict__ key,
                                          const float *__restrict__ h,
                                          const float *__restrict__ norm_key,
                                          const float *__restrict__ norm_query,
                                          float *__restrict__ s_out)
        {
            const int c = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            const float *kc = key + c * 2048;
            const float *hc = h + c * 2048;
            const float *wk = norm_key + c * 2048;
            const float *wq = norm_query + c * 2048;
            float sk = 0.0f, sq = 0.0f;
            for (int i = tid; i < 2048; i += 256)
            {
                const float kv = kc[i];
                const float hv = hc[i];
                sk = fmaf(kv, kv, sk);
                sq = fmaf(hv, hv, sq);
            }
            sk = warp_sum(sk);
            sq = warp_sum(sq);
            __shared__ float sk_tot, sq_tot;
            if (lane == 0)
                red[warp] = sk;
            __syncthreads();
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                sk_tot = t;
            }
            __syncthreads();
            if (lane == 0)
                red[warp] = sq;
            __syncthreads();
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                sq_tot = t;
            }
            __syncthreads();
            const float ik = rsqrtf(sk_tot / 2048.0f + 1e-6f);
            const float iq = rsqrtf(sq_tot / 2048.0f + 1e-6f);
            float dot = 0.0f;
            for (int i = tid; i < 2048; i += 256)
            {
                const float kn = kc[i] * ik * wk[i];
                const float qn = hc[i] * iq * wq[i];
                dot = fmaf(kn, qn, dot);
            }
            dot = warp_sum(dot);
            if (lane == 0)
                red[warp] = dot;
            __syncthreads();
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                s_out[c] = t * 0.02209708691207961f; // 1/sqrt(2048)
            }
        }

        // Apply PLE residual update and advance 9-row history ring.
        // One block per stream c (4 blocks x 256 threads).
        __global__ void ple_apply_kernel(const float *__restrict__ value,
                                         float *__restrict__ h,
                                         const float *__restrict__ s,
                                         const float *__restrict__ norm_conv,
                                         const uint16_t *__restrict__ conv_w_f16,
                                         float *__restrict__ hist_ring, int pos,
                                         const int32_t *pos_dev)
        {
            if (pos_dev != nullptr)
                pos = *pos_dev;
            const int c = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float buf[2048];
            __shared__ float red[8];
            const float sc = s[c];
            const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            const float sign = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            const float gate = sigmoidf_dev(sign * mag);
            const int base = c * 2048;
            float ss = 0.0f;
            for (int i = tid; i < 2048; i += 256)
            {
                const float g = value[i] * gate;
                buf[i] = g;
            }
            __syncthreads();
            for (int i = tid; i < 2048; i += 256)
                ss = fmaf(buf[i], buf[i], ss);
            ss = warp_sum(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                inv = rsqrtf(t / 2048.0f + 1e-6f);
            }
            __syncthreads();
            const float iv = inv;
            for (int i = tid; i < 2048; i += 256)
                buf[i] = buf[i] * iv * norm_conv[base + i];
            __syncthreads();
            const int slot = pos % 9;
            for (int i = tid; i < 2048; i += 256)
            {
                const int ch = base + i;
                const int i0 = (pos - 9 + 9) % 9; // == slot, oldest
                const int i1 = (pos - 6 + 18) % 9;
                const int i2 = (pos - 3 + 18) % 9;
                const uint16_t *wr = conv_w_f16 + ch * 4;
                const float x0 = hist_ring[i0 * 8192 + ch];
                const float x1 = hist_ring[i1 * 8192 + ch];
                const float x2 = hist_ring[i2 * 8192 + ch];
                const float x3 = buf[i];
                const float w0 = half_bits_to_float(wr[0]);
                const float w1 = half_bits_to_float(wr[1]);
                const float w2 = half_bits_to_float(wr[2]);
                const float w3 = half_bits_to_float(wr[3]);
                const float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                const float conv = acc * sigmoidf_dev(acc);
                hist_ring[slot * 8192 + ch] = x3;
                h[ch] += value[i] * gate + conv;
            }
        }

        __global__ void ple_scores_batch_kernel(const float *__restrict__ key,
                                                const float *__restrict__ h,
                                                const float *__restrict__ norm_key,
                                                const float *__restrict__ norm_query,
                                                float *__restrict__ s_out, int T)
        {
            const int t = static_cast<int>(blockIdx.x);
            const int c = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            const float *kc = key + static_cast<size_t>(t) * 8192 + c * 2048;
            const float *hc = h + static_cast<size_t>(t) * 8192 + c * 2048;
            const float *wk = norm_key + c * 2048;
            const float *wq = norm_query + c * 2048;
            float sk = 0.0f, sq = 0.0f;
            for (int i = tid; i < 2048; i += 256)
            {
                const float kv = kc[i];
                const float hv = hc[i];
                sk = fmaf(kv, kv, sk);
                sq = fmaf(hv, hv, sq);
            }
            sk = warp_sum(sk);
            sq = warp_sum(sq);
            __shared__ float sk_tot, sq_tot;
            if (lane == 0)
                red[warp] = sk;
            __syncthreads();
            if (tid == 0)
            {
                float tsum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    tsum += red[i];
                sk_tot = tsum;
            }
            __syncthreads();
            if (lane == 0)
                red[warp] = sq;
            __syncthreads();
            if (tid == 0)
            {
                float tsum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    tsum += red[i];
                sq_tot = tsum;
            }
            __syncthreads();
            const float ik = rsqrtf(sk_tot / 2048.0f + 1e-6f);
            const float iq = rsqrtf(sq_tot / 2048.0f + 1e-6f);
            float dot = 0.0f;
            for (int i = tid; i < 2048; i += 256)
                dot = fmaf(kc[i] * ik * wk[i], hc[i] * iq * wq[i], dot);
            dot = warp_sum(dot);
            if (lane == 0)
                red[warp] = dot;
            __syncthreads();
            if (tid == 0)
            {
                float tsum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    tsum += red[i];
                s_out[t * 4 + c] = tsum * 0.02209708691207961f;
            }
        }

        __global__ void ple_apply_norm_batch_kernel(const float *__restrict__ value,
                                                    const float *__restrict__ s,
                                                    const float *__restrict__ norm_conv,
                                                    float *__restrict__ buf, int base_pos, int T)
        {
            const int c = static_cast<int>(blockIdx.y);
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[8];
            __shared__ float inv;
            (void)base_pos;
            const float sc = s[t * 4 + c];
            const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            const float sign = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            const float gate = sigmoidf_dev(sign * mag);
            const float *vt = value + static_cast<size_t>(t) * 2048;
            float *bt = buf + static_cast<size_t>(t) * 8192 + c * 2048;
            float ss = 0.0f;
            for (int i = tid; i < 2048; i += 256)
            {
                const float g = vt[i] * gate;
                ss = fmaf(g, g, ss);
            }
            ss = warp_sum(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            if (tid == 0)
            {
                float tsum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    tsum += red[i];
                inv = rsqrtf(tsum / 2048.0f + 1e-6f);
            }
            __syncthreads();
            const float iv = inv;
            const float *nc = norm_conv + c * 2048;
            for (int i = tid; i < 2048; i += 256)
                bt[i] = vt[i] * gate * iv * nc[i];
        }

        __global__ void ple_conv_update_batch_kernel(const float *__restrict__ value,
                                                     const float *__restrict__ s,
                                                     const uint16_t *__restrict__ conv_w_f16,
                                                     const float *__restrict__ buf,
                                                     float *__restrict__ hist_ring,
                                                     float *__restrict__ h, int base_pos, int T)
        {
            const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
            if (ch >= 8192)
                return;
            const int c = ch / 2048;
            const int i = ch & 2047;
            float ring[9];
#pragma unroll
            for (int j = 0; j < 9; ++j)
                ring[j] = hist_ring[static_cast<size_t>(j) * 8192 + ch];
            const uint16_t *wr = conv_w_f16 + ch * 4;
            const float w0 = half_bits_to_float(wr[0]);
            const float w1 = half_bits_to_float(wr[1]);
            const float w2 = half_bits_to_float(wr[2]);
            const float w3 = half_bits_to_float(wr[3]);
            for (int t = 0; t < T; ++t)
            {
                const int pos = base_pos + t;
                const int slot = pos % 9;
                const int i0 = (pos - 9 + 9) % 9;
                const int i1 = (pos - 6 + 18) % 9;
                const int i2 = (pos - 3 + 18) % 9;
                const float x3 = buf[static_cast<size_t>(t) * 8192 + ch];
                const float acc = w0 * ring[i0] + w1 * ring[i1] + w2 * ring[i2] + w3 * x3;
                const float conv = acc * sigmoidf_dev(acc);
                ring[slot] = x3;
                const float sc = s[t * 4 + c];
                const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
                const float sign = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
                const float gate = sigmoidf_dev(sign * mag);
                const float v = value[static_cast<size_t>(t) * 2048 + i] * gate;
                h[static_cast<size_t>(t) * 8192 + ch] += v + conv;
            }
#pragma unroll
            for (int j = 0; j < 9; ++j)
                hist_ring[static_cast<size_t>(j) * 8192 + ch] = ring[j];
        }

    } // namespace

    void ple_scores(const float *key, const float *h, const float *norm_key,
                    const float *norm_query, float *s_out, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "ple_scores");
        ple_scores_kernel<<<4, 256, 0, stream>>>(key, h, norm_key, norm_query, s_out);
        QWEN4_CHECK(cudaGetLastError(), "ple_scores launch", device);
    }

    void ple_apply(const float *value, float *h, const float *s,
                   const float *norm_conv, const uint16_t *conv_w_f16, float *hist_ring,
                   int pos, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "ple_apply");
        ple_apply_kernel<<<4, 256, 0, stream>>>(value, h, s, norm_conv, conv_w_f16, hist_ring,
                                                pos, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "ple_apply launch", device);
    }

    void ple_apply_dyn(const float *value, float *h, const float *s,
                       const float *norm_conv, const uint16_t *conv_w_f16, float *hist_ring,
                       const int32_t *pos_dev, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "ple_apply_dyn");
        ple_apply_kernel<<<4, 256, 0, stream>>>(value, h, s, norm_conv, conv_w_f16, hist_ring,
                                                0, pos_dev);
        QWEN4_CHECK(cudaGetLastError(), "ple_apply_dyn launch", device);
    }

    void ple_scores_batch(const float *key, const float *h, const float *norm_key,
                          const float *norm_query, float *s_out, int T, int device,
                          cudaStream_t stream)
    {
        DeviceGuard guard(device, "ple_scores_batch");
        ple_scores_batch_kernel<<<dim3(T, 4), 256, 0, stream>>>(key, h, norm_key, norm_query,
                                                                s_out, T);
        QWEN4_CHECK(cudaGetLastError(), "ple_scores_batch launch", device);
    }

    void ple_apply_batch(const float *value, const float *s, const float *norm_conv,
                         const uint16_t *conv_w_f16, float *buf, float *hist_ring, float *h,
                         int base_pos, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "ple_apply_batch");
        ple_apply_norm_batch_kernel<<<dim3(T, 4), 256, 0, stream>>>(value, s, norm_conv, buf,
                                                                    base_pos, T);
        QWEN4_CHECK(cudaGetLastError(), "ple_apply_norm_batch launch", device);
        ple_conv_update_batch_kernel<<<64, 128, 0, stream>>>(value, s, conv_w_f16, buf, hist_ring,
                                                             h, base_pos, T);
        QWEN4_CHECK(cudaGetLastError(), "ple_conv_update_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
