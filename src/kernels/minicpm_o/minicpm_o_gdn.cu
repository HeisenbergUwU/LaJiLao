// MiniCPM-o 5.5 Thinker Gated DeltaNet kernels (recurrence + SiLU-gated RMSNorm).
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "minicpm_o_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        // One block per (value head, 16-column group). Same recurrence as the
        // Qwen4 GDN kernel, but Qwen3.5 uses SiLU-gated RMSNorm on the output.
        __global__ void __launch_bounds__(128) gdn_recurrence_kernel(
            const float *__restrict__ qn, const float *__restrict__ kn,
            const float *__restrict__ conv_out, const float *__restrict__ ssm_a,
            const float *__restrict__ dt_bias, const float *__restrict__ beta_raw,
            const float *__restrict__ alpha_raw, float *__restrict__ state,
            float *__restrict__ tmp_o)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int col_group = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int col_in_warp = lane >> 3;
            const int lane_in_col = lane & 7;
            const int col = col_group * 16 + warp * 4 + col_in_warp;
            if (col >= kGdnHeadDim)
                return;

            // GGUF V heads are stored in tiled order: value head h maps to k head h % 16.
            const int khead = h % kGdnKHeads;
            const float beta = 1.0f / (1.0f + expf(-beta_raw[h]));
            const float av = alpha_raw[h] + dt_bias[h];
            const float sp = (av > 20.0f) ? av : log1pf(expf(av));
            const float decay = expf(ssm_a[h] * sp);

            float *st = state + static_cast<size_t>(h) * kGdnHeadDim * kGdnHeadDim +
                        static_cast<size_t>(col) * kGdnHeadDim;
            const float *qrow = qn + khead * kGdnHeadDim;
            const float *krow = kn + khead * kGdnHeadDim;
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
            const float vval = conv_out[2 * kGdnKeyDim + h * kGdnHeadDim + col];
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
                tmp_o[h * kGdnHeadDim + col] = attn * 0.08838834764831845f; // 1/sqrt(128)
        }

        __global__ void __launch_bounds__(128) gdn_gate_norm_kernel(
            const float *__restrict__ tmp_o, const float *__restrict__ z,
            const float *__restrict__ ssm_norm, float *__restrict__ out, float eps)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[4];
            const float v = tmp_o[h * kGdnHeadDim + tid];
            const float ss = warp_sum_all(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            const float total = red[0] + red[1] + red[2] + red[3];
            const float inv = rsqrtf(total / static_cast<float>(kGdnHeadDim) + eps);
            const int off = h * kGdnHeadDim + tid;
            out[off] = v * inv * ssm_norm[tid] * silu_f(z[off]);
        }

        __global__ void __launch_bounds__(128) gdn_recurrence_tp_kernel(
            const float *__restrict__ qn, const float *__restrict__ kn,
            const float *__restrict__ conv_out, const float *__restrict__ ssm_a,
            const float *__restrict__ dt_bias, const float *__restrict__ beta_raw,
            const float *__restrict__ alpha_raw, float *__restrict__ state,
            float *__restrict__ tmp_o)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int col_group = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int col_in_warp = lane >> 3;
            const int lane_in_col = lane & 7;
            const int col = col_group * 16 + warp * 4 + col_in_warp;
            if (col >= kGdnHeadDim)
                return;
            const int khead = h & 7;
            const float beta = 1.0f / (1.0f + expf(-beta_raw[h]));
            const float av = alpha_raw[h] + dt_bias[h];
            const float sp = (av > 20.0f) ? av : log1pf(expf(av));
            const float decay = expf(ssm_a[h] * sp);

            float *st = state + static_cast<size_t>(h) * kGdnHeadDim * kGdnHeadDim +
                        static_cast<size_t>(col) * kGdnHeadDim;
            const float *qrow = qn + khead * kGdnHeadDim;
            const float *krow = kn + khead * kGdnHeadDim;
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
            const float vval = conv_out[kGdnKeyDim + h * kGdnHeadDim + col];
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
                tmp_o[h * kGdnHeadDim + col] = attn * 0.08838834764831845f;
        }

        __global__ void __launch_bounds__(128) gdn_gate_norm_tp_kernel(
            const float *__restrict__ tmp_o, const float *__restrict__ z,
            const float *__restrict__ ssm_norm, float *__restrict__ out, float eps)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[4];
            const float v = tmp_o[h * kGdnHeadDim + tid];
            const float ss = warp_sum_all(v * v);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            const float total = red[0] + red[1] + red[2] + red[3];
            const float inv = rsqrtf(total / static_cast<float>(kGdnHeadDim) + eps);
            const int off = h * kGdnHeadDim + tid;
            out[off] = v * inv * ssm_norm[tid] * silu_f(z[off]);
        }
    } // namespace

    void gdn_recurrence(const float *qn, const float *kn, const float *conv_out,
                        const float *ssm_a, const float *dt_bias, const float *beta_raw,
                        const float *alpha_raw, float *state, float *tmp_o, int device,
                        cudaStream_t stream)
    {
        set_device(device);
        gdn_recurrence_kernel<<<dim3(kGdnVHeads, kGdnHeadDim / 16), 128, 0, stream>>>(
            qn, kn, conv_out, ssm_a, dt_bias, beta_raw, alpha_raw, state, tmp_o);
        check_launch(cudaGetLastError(), "gdn_recurrence", device);
    }

    void gdn_gate_norm(const float *tmp_o, const float *z, const float *ssm_norm, float *out,
                       float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        gdn_gate_norm_kernel<<<kGdnVHeads, 128, 0, stream>>>(tmp_o, z, ssm_norm, out, eps);
        check_launch(cudaGetLastError(), "gdn_gate_norm", device);
    }


    void gdn_recurrence_tp(const float *qn, const float *kn, const float *conv_out,
                           const float *ssm_a, const float *dt_bias, const float *beta_raw,
                           const float *alpha_raw, float *state, float *tmp_o, int device,
                           cudaStream_t stream)
    {
        set_device(device);
        gdn_recurrence_tp_kernel<<<dim3(16, kGdnHeadDim / 16), 128, 0, stream>>>(
            qn, kn, conv_out, ssm_a, dt_bias, beta_raw, alpha_raw, state, tmp_o);
        check_launch(cudaGetLastError(), "gdn_recurrence_tp", device);
    }

    void gdn_gate_norm_tp(const float *tmp_o, const float *z, const float *ssm_norm, float *out,
                          float eps, int device, cudaStream_t stream)
    {
        set_device(device);
        gdn_gate_norm_tp_kernel<<<16, 128, 0, stream>>>(tmp_o, z, ssm_norm, out, eps);
        check_launch(cudaGetLastError(), "gdn_gate_norm_tp", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
