// Cascade-3 Mamba2 mixer kernels (depthwise conv1d, SSM step, gated grouped RMSNorm).
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __global__ void __launch_bounds__(256) mamba_conv_step_kernel(
            const float *__restrict__ xbc_in, const float *__restrict__ conv_w,
            const float *__restrict__ conv_b, float *__restrict__ hist,
            float *__restrict__ conv_out, int conv_dim)
        {
            const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (ch >= conv_dim)
                return;
            const float h0 = hist[ch];
            const float h1 = hist[conv_dim + ch];
            const float h2 = hist[2 * conv_dim + ch];
            const float x = xbc_in[ch];
            const float *w = conv_w + static_cast<size_t>(ch) * 4;
            const float v = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x + conv_b[ch];
            hist[ch] = h1;
            hist[conv_dim + ch] = h2;
            hist[2 * conv_dim + ch] = x;
            conv_out[ch] = silu_f(v);
        }

        // One block per head, 256 threads = 4 chunks of 32 state entries per
        // head_dim element (state layout [head][state][head_dim]).
        __global__ void __launch_bounds__(256) mamba_ssm_step_kernel(
            const float *__restrict__ conv_out, const float *__restrict__ z,
            const float *__restrict__ dt_raw, const float *__restrict__ dt_bias,
            const float *__restrict__ ssm_a, const float *__restrict__ ssm_d,
            float *__restrict__ state, float *__restrict__ yraw)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int q = tid >> 6; // 0..3 state chunk
            const int d = tid & 63;
            const float dt_pre = dt_raw[h] + dt_bias[h];
            const float dt = dt_pre > 20.0f ? dt_pre : log1pf(expf(dt_pre));
            const float dA = expf(dt * ssm_a[h]);
            const int g = h / (kMambaHeads / kMambaGroups);
            const float *B = conv_out + kMambaInner + g * kMambaState;
            const float *C = conv_out + kMambaInner + kMambaGroups * kMambaState +
                             g * kMambaState;
            const float xv = conv_out[h * kMambaHeadDim + d];
            const float scaled_x = dt * xv;
            const int n0 = q * 32;
            float *st = state + (static_cast<size_t>(h) * kMambaState + n0) * kMambaHeadDim + d;
            float ydot = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i)
            {
                const float s = fmaf(st[static_cast<size_t>(i) * kMambaHeadDim], dA,
                                     scaled_x * B[n0 + i]);
                st[static_cast<size_t>(i) * kMambaHeadDim] = s;
                ydot = fmaf(s, C[n0 + i], ydot);
            }
            __shared__ float sy[4][64];
            sy[q][d] = ydot;
            __syncthreads();
            if (q == 0)
            {
                const float total = sy[0][d] + sy[1][d] + sy[2][d] + sy[3][d];
                yraw[h * kMambaHeadDim + d] = fmaf(ssm_d[h], xv, total);
            }
            (void)z;
        }

        // Grouped RMSNorm with SiLU gate: out = rmsnorm_group(yraw * silu(z)) * w.
        __global__ void __launch_bounds__(256) mamba_gated_norm_kernel(
            const float *__restrict__ yraw, const float *__restrict__ z,
            const float *__restrict__ w, float *__restrict__ out, int group_size,
            float eps)
        {
            const int g = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const size_t base = static_cast<size_t>(g) * group_size;
            __shared__ float red[8];
            float ss = 0.0f;
            for (int i = tid; i < group_size; i += 256)
            {
                const float v = yraw[base + i] * silu_f(z[base + i]);
                out[base + i] = v;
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
                out[base + i] *= inv_s * w[base + i];
        }

        // Fused gated grouped RMSNorm + Q8_1 quantization for decode ssm_out.
        __global__ void __launch_bounds__(256) mamba_gated_norm_q8_1_kernel(
            const float *__restrict__ yraw, const float *__restrict__ z,
            const float *__restrict__ w, Q81 *__restrict__ out, int group_size, float eps)
        {
            const int g = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const size_t base = static_cast<size_t>(g) * group_size;
            __shared__ float red[8];
            float ss = 0.0f;
            for (int i = tid; i < group_size; i += 256)
            {
                const float v = yraw[base + i] * silu_f(z[base + i]);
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
            const int nblk = group_size / 32;
            Q81 *dst = out + static_cast<size_t>(g) * nblk;
            for (int b = warp; b < nblk; b += 8)
            {
                const int idx = b * 32 + lane;
                const float v = yraw[base + idx] * silu_f(z[base + idx]) * inv_s *
                                w[base + idx];
                write_q8_block_from_warp(v, lane, dst + b);
            }
        }
    } // namespace

    void mamba_conv_step(const float *xbc_in, const float *conv_w, const float *conv_b,
                         float *hist, float *conv_out, int conv_dim, int device,
                         cudaStream_t stream)
    {
        if (conv_dim <= 0)
            throw std::invalid_argument("mamba_conv_step: invalid conv_dim");
        set_device(device);
        mamba_conv_step_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
            xbc_in, conv_w, conv_b, hist, conv_out, conv_dim);
        check_launch(cudaGetLastError(), "mamba_conv_step", device);
    }

    void mamba_ssm_step(const float *conv_out, const float *z, const float *dt_raw,
                        const float *dt_bias, const float *ssm_a, const float *ssm_d,
                        float *state, float *yraw, int device, cudaStream_t stream)
    {
        set_device(device);
        mamba_ssm_step_kernel<<<kMambaHeads, 256, 0, stream>>>(
            conv_out, z, dt_raw, dt_bias, ssm_a, ssm_d, state, yraw);
        check_launch(cudaGetLastError(), "mamba_ssm_step", device);
    }

    void mamba_gated_norm(const float *yraw, const float *z, const float *ssm_norm,
                          float *out, int group_size, int groups, float eps, int device,
                          cudaStream_t stream)
    {
        if (group_size <= 0 || groups <= 0)
            throw std::invalid_argument("mamba_gated_norm: invalid group shape");
        set_device(device);
        mamba_gated_norm_kernel<<<groups, 256, 0, stream>>>(
            yraw, z, ssm_norm, out, group_size, eps);
        check_launch(cudaGetLastError(), "mamba_gated_norm", device);
    }

    void mamba_gated_norm_q8_1(const float *yraw, const float *z, const float *ssm_norm,
                               Q81 *out, int group_size, int groups, float eps, int device,
                               cudaStream_t stream)
    {
        if (group_size <= 0 || (group_size % 32) != 0 || groups <= 0)
            throw std::invalid_argument("mamba_gated_norm_q8_1: invalid group shape");
        set_device(device);
        mamba_gated_norm_q8_1_kernel<<<groups, 256, 0, stream>>>(
            yraw, z, ssm_norm, out, group_size, eps);
        check_launch(cudaGetLastError(), "mamba_gated_norm_q8_1", device);
    }
} // namespace lajilao::models::cascade3::kernels
