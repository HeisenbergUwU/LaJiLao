// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_hc_device.cuh"

#include <cooperative_groups.h>

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // HC finalize: mixed = mean_c xn_c * sigmoid(gate_c), plus split Q8 and Q8_1.
        // grid = 8 blocks x 256 threads (64 warps); warp w handles 32-dim block w.
        __global__ void hc_finalize_split_kernel(const float *__restrict__ xn,
                                                 const float *__restrict__ gate,
                                                 float *__restrict__ x_out,
                                                 int8_t *__restrict__ x_q,
                                                 uint16_t *__restrict__ x_d,
                                                 Q81Block *__restrict__ x_q81, int hc, int dim)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int b = static_cast<int>(blockIdx.x) * 8 + warp;
            const int blocks = dim >> 5;
            if (b >= blocks)
                return;
            const int d = b * 32 + lane;
            float v = 0.0f;
            for (int c = 0; c < hc; ++c)
            {
                const float g = gate[static_cast<size_t>(c) * dim + d];
                v += xn[static_cast<size_t>(c) * dim + d] * sigmoidf_dev(g);
            }
            v /= static_cast<float>(hc);
            x_out[d] = v;
            write_split_block_from_warp(v, lane, x_q + b * 32, x_d + b);
            if (x_q81 != nullptr)
                write_q8_block_from_warp(v, lane, x_q81 + b);
        }

        template <bool HasPeer>
        __global__ void hc_update_norm_kernel(float *__restrict__ h,
                                              const float *__restrict__ local_y,
                                              const float *__restrict__ peer_y,
                                              const float *__restrict__ raw,
                                              const float *__restrict__ next_norm,
                                              float *__restrict__ xn_out,
                                              int8_t *__restrict__ out_q,
                                              uint16_t *__restrict__ out_d, int hc, int dim,
                                              float eps, float inv_hc,
                                              const int32_t *peer_flag,
                                              const int32_t *epoch)
        {
            wait_peer_flag(peer_flag, epoch);
            const int stream = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float wg = 2.0f * sigmoidf_dev(raw[stream] * inv_hc);
            float *hs = h + static_cast<size_t>(stream) * dim;
            const float *ns = next_norm + static_cast<size_t>(stream) * dim;
            float ss = 0.0f;
#pragma unroll 8
            for (int i = tid; i < dim; i += 1024)
            {
                float y = local_y[i];
                if constexpr (HasPeer)
                    y += load_peer_f32(peer_y + i);
                const float hv = hs[i] + y * wg;
                hs[i] = hv;
                ss = fmaf(hv, hv, ss);
            }
            ss = warp_sum(ss);
            __shared__ float red[32];
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 32; ++i)
                    t += red[i];
                inv = rsqrtf(t / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            const float iv = inv;
            const int blocks = dim >> 5;
            const int total_blocks = hc * blocks;
            int8_t *dstq = out_q + static_cast<size_t>(stream) * dim;
            uint16_t *dstd = out_d + static_cast<size_t>(stream) * blocks;
#pragma unroll 2
            for (int b = warp; b < blocks; b += 32)
            {
                const int i = b * 32 + lane;
                const float v = hs[i] * iv * ns[i];
                xn_out[static_cast<size_t>(stream) * dim + i] = v;
                write_split_block_from_warp(v, lane, dstq + b * 32, dstd + b);
            }
            (void)total_blocks;
        }

        // Fused allreduce(h) + residual update only (before PLE at layer 1).
        __global__ void hc_update_only_kernel(float *__restrict__ h,
                                              const float *__restrict__ local_y,
                                              const float *__restrict__ peer_y,
                                              const float *__restrict__ raw, int hc, int dim,
                                              float inv_hc, const int32_t *peer_flag,
                                              const int32_t *epoch)
        {
            wait_peer_flag(peer_flag, epoch);
            const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
            __shared__ float wgate[4];
            if (threadIdx.x < static_cast<unsigned>(hc))
                wgate[threadIdx.x] = 2.0f * sigmoidf_dev(raw[threadIdx.x] * inv_hc);
            __syncthreads();
            if (idx >= dim)
                return;
            const float y = local_y[idx] + load_peer_f32(peer_y + idx);
            for (int c = 0; c < hc; ++c)
                h[static_cast<size_t>(c) * dim + idx] += y * wgate[c];
        }

        __global__ void signal_flag_kernel(int32_t *flag, const int32_t *epoch)
        {
            if (threadIdx.x == 0)
            {
                __threadfence_system();
                *reinterpret_cast<volatile int32_t *>(flag) = *reinterpret_cast<const volatile int32_t *>(epoch);
            }
        }

        // HC write: h[c,d] += y[d] * 2*sigmoid(raw[c] / hc).
        __global__ void hc_write_kernel(float *__restrict__ h, const float *__restrict__ y,
                                        const float *__restrict__ raw, int hc, int dim,
                                        float inv_hc)
        {
            __shared__ float wgate[4];
            if (threadIdx.x < static_cast<unsigned>(hc))
                wgate[threadIdx.x] = 2.0f * sigmoidf_dev(raw[threadIdx.x] * inv_hc);
            __syncthreads();
            const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                            static_cast<int>(threadIdx.x);
            if (idx >= dim)
                return;
            const float yv = y[idx];
            for (int c = 0; c < hc; ++c)
                h[static_cast<size_t>(c) * dim + idx] += yv * wgate[c];
        }

        template <bool WriteXn>
        __global__ void __launch_bounds__(256) hc_update_norm_batch2_kernel(
            float *__restrict__ h, const float *__restrict__ local_y,
            const float *__restrict__ peer_y, const float *__restrict__ raw,
            const float *__restrict__ next_norm, float *__restrict__ xn_out,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d,
            float *__restrict__ inv_out, int T, int hc, int dim, float eps, float inv_hc,
            int raw_stride, int raw_off)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[4][8];
            __shared__ float inv[4];
            float wg[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                wg[c] = 2.0f *
                        sigmoidf_dev(raw[static_cast<size_t>(t) * raw_stride + raw_off + c] *
                                     inv_hc);
            float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float *ly = local_y + static_cast<size_t>(t) * dim;
            const float *py = peer_y + static_cast<size_t>(t) * dim;
            if (dim == 2048)
            {
                float hv[8][4];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int i = tid + j * 256;
                    const float y = ly[i] + load_peer_f32(py + i);
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        float *hs = h + (static_cast<size_t>(t) * 4 + c) * dim;
                        const float v = hs[i] + y * wg[c];
                        hs[i] = v;
                        hv[j][c] = v;
                        ss[c] = fmaf(v, v, ss[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const float ssum = warp_sum(ss[c]);
                    if (lane == 0)
                        red[c][warp] = ssum;
                }
                __syncthreads();
                if (tid < 4)
                {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        tot += red[tid][w];
                    inv[tid] = rsqrtf(tot / static_cast<float>(dim) + eps);
                }
                __syncthreads();
                if constexpr (!WriteXn)
                {
                    if (tid < 4)
                        inv_out[static_cast<size_t>(t) * 4 + tid] = inv[tid];
                }
                const int blocks = dim >> 5;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int b = warp + j * 8;
                    const int i = b * 32 + lane;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        const size_t idx = (static_cast<size_t>(t) * 4 + c) * dim + i;
                        const float v = hv[j][c] * inv[c] *
                                        next_norm[static_cast<size_t>(c) * dim + i];
                        if constexpr (WriteXn)
                            xn_out[idx] = v;
                        write_split_block_from_warp(
                            v, lane, out_q + (static_cast<size_t>(t) * 4 + c) * dim + b * 32,
                            out_d + (static_cast<size_t>(t) * 4 + c) * blocks + b);
                    }
                }
                (void)hc;
                return;
            }
            for (int i = tid; i < dim; i += 256)
            {
                const float y = ly[i] + load_peer_f32(py + i);
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    float *hs = h + (static_cast<size_t>(t) * 4 + c) * dim;
                    const float hv = hs[i] + y * wg[c];
                    hs[i] = hv;
                    ss[c] = fmaf(hv, hv, ss[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float ssum = warp_sum(ss[c]);
                if (lane == 0)
                    red[c][warp] = ssum;
            }
            __syncthreads();
            if (tid < 4)
            {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    tot += red[tid][w];
                inv[tid] = rsqrtf(tot / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            if constexpr (!WriteXn)
            {
                if (tid < 4)
                    inv_out[static_cast<size_t>(t) * 4 + tid] = inv[tid];
            }
            const int blocks = dim >> 5;
            for (int cb = warp; cb < 4 * blocks; cb += 8)
            {
                const int c = cb / blocks;
                const int b = cb - c * blocks;
                const int i = b * 32 + lane;
                const size_t idx = (static_cast<size_t>(t) * 4 + c) * dim + i;
                const float v = h[idx] * inv[c] * next_norm[static_cast<size_t>(c) * dim + i];
                if constexpr (WriteXn)
                    xn_out[idx] = v;
                write_split_block_from_warp(
                    v, lane, out_q + (static_cast<size_t>(t) * 4 + c) * dim + b * 32,
                    out_d + (static_cast<size_t>(t) * 4 + c) * blocks + b);
            }
            (void)hc;
        }

        template <bool HasPeer>
        __global__ void hc_update_norm_batch_kernel(
            float *__restrict__ h, const float *__restrict__ local_y,
            const float *__restrict__ peer_y, const float *__restrict__ raw,
            const float *__restrict__ next_norm, float *__restrict__ xn_out,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d, int T, int hc, int dim,
            float eps, float inv_hc, int raw_stride, int raw_off)
        {
            const int t = static_cast<int>(blockIdx.x) / hc;
            const int c = static_cast<int>(blockIdx.x) % hc;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int blocks = dim >> 5;
            const float wg =
                2.0f * sigmoidf_dev(raw[static_cast<size_t>(t) * raw_stride + raw_off + c] * inv_hc);
            const size_t idx = static_cast<size_t>(t * hc + c);
            float *hs = h + idx * dim;
            const float *ly = local_y + static_cast<size_t>(t) * dim;
            const float *py = peer_y + static_cast<size_t>(t) * dim;
            const float *ns = next_norm + static_cast<size_t>(c) * dim;
            float ss = 0.0f;
            for (int i = tid; i < dim; i += 256)
            {
                float y = ly[i];
                if constexpr (HasPeer)
                    y += load_peer_f32(py + i);
                const float hv = hs[i] + y * wg;
                hs[i] = hv;
                ss = fmaf(hv, hv, ss);
            }
            __shared__ float red[8];
            ss = warp_sum(ss);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float total = 0.0f;
                for (int i = 0; i < 8; ++i)
                    total += red[i];
                inv = rsqrtf(total / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            const float iv = inv;
            float *xn = xn_out + idx * dim;
            int8_t *dstq = out_q + idx * dim;
            uint16_t *dstd = out_d + idx * blocks;
            for (int b = warp; b < blocks; b += 8)
            {
                const int i = b * 32 + lane;
                const float v = hs[i] * iv * ns[i];
                xn[i] = v;
                write_split_block_from_warp(v, lane, dstq + b * 32, dstd + b);
            }
        }

        __global__ void hc_update_only_batch_kernel(
            float *__restrict__ h, const float *__restrict__ local_y,
            const float *__restrict__ peer_y, const float *__restrict__ raw, int hc, int dim,
            float inv_hc, int raw_stride, int raw_off)
        {
            const int t = static_cast<int>(blockIdx.y);
            const int idx =
                static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx >= dim)
                return;
            __shared__ float wgate[4];
            if (threadIdx.x < static_cast<unsigned>(hc))
                wgate[threadIdx.x] =
                    2.0f * sigmoidf_dev(raw[static_cast<size_t>(t) * raw_stride + raw_off +
                                             threadIdx.x] * inv_hc);
            __syncthreads();
            const float y = local_y[static_cast<size_t>(t) * dim + idx] +
                            load_peer_f32(peer_y + static_cast<size_t>(t) * dim + idx);
            for (int c = 0; c < hc; ++c)
                h[static_cast<size_t>(t * hc + c) * dim + idx] += y * wgate[c];
        }

        __global__ void hc_up_act_quant_batch_kernel(const float *__restrict__ lo_raw,
                                                     int raw_stride, int8_t *__restrict__ act_q,
                                                     uint16_t *__restrict__ act_d, int T)
        {
            const int b = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int lane = static_cast<int>(threadIdx.x);
            const float p = lo_raw[static_cast<size_t>(t) * raw_stride + b * 32 + lane];
            const float z = p * 0.25f;
            const float v = z * sigmoidf_dev(z);
            write_split_block_from_warp(v, lane,
                                        act_q + static_cast<size_t>(t) * 256u + b * 32,
                                        act_d + static_cast<size_t>(t) * 8u + b);
        }

        __global__ void hc_finalize_batch_kernel(const float *__restrict__ pre,
                                                 const float *__restrict__ xn,
                                                 float *__restrict__ x_out,
                                                 int8_t *__restrict__ xq,
                                                 uint16_t *__restrict__ xd_out,
                                                 Q81Block *__restrict__ xq81, int dim, int T)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int t = static_cast<int>(blockIdx.y) * 8 + warp;
            if (t >= T)
                return;
            const int d = static_cast<int>(blockIdx.x) * 32 + lane;
            const size_t base = static_cast<size_t>(t) * (4u * static_cast<size_t>(dim)) + d;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c)
                v += xn[base + static_cast<size_t>(c) * dim] *
                     sigmoidf_dev(pre[base + static_cast<size_t>(c) * dim]);
            v *= 0.25f;
            const size_t tok = static_cast<size_t>(t);
            x_out[tok * dim + d] = v;
            write_split_block_from_warp(v, lane, xq + tok * dim + blockIdx.x * 32,
                                        xd_out + tok * (dim / 32) + blockIdx.x);
            if (xq81 != nullptr)
                write_q8_block_from_warp(v, lane, xq81 + tok * (dim / 32) + blockIdx.x);
        }

        __global__ void hc_finalize_norm_batch_kernel(const float *__restrict__ pre,
                                                      const float *__restrict__ h,
                                                      const float *__restrict__ inv_t,
                                                      const float *__restrict__ norm,
                                                      float *__restrict__ x_out,
                                                      int8_t *__restrict__ xq,
                                                      uint16_t *__restrict__ xd_out,
                                                      Q81Block *__restrict__ xq81,
                                                      int dim, int T)
        {
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int t = static_cast<int>(blockIdx.y) * 8 + warp;
            if (t >= T)
                return;
            const int d = static_cast<int>(blockIdx.x) * 32 + lane;
            const size_t base = static_cast<size_t>(t) * (4u * static_cast<size_t>(dim)) + d;
            const float *iv = inv_t + static_cast<size_t>(t) * 4u;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float xn = h[base + static_cast<size_t>(c) * dim] * iv[c] *
                                 norm[static_cast<size_t>(c) * dim + d];
                v += xn * sigmoidf_dev(pre[base + static_cast<size_t>(c) * dim]);
            }
            v *= 0.25f;
            const size_t tok = static_cast<size_t>(t);
            x_out[tok * dim + d] = v;
            write_split_block_from_warp(v, lane, xq + tok * dim + blockIdx.x * 32,
                                        xd_out + tok * (dim / 32) + blockIdx.x);
            if (xq81 != nullptr)
                write_q8_block_from_warp(v, lane, xq81 + tok * (dim / 32) + blockIdx.x);
        }

        __global__ void __launch_bounds__(512) hc_update_read_fused_kernel(
            float *__restrict__ h, const float *__restrict__ local_y,
            const float *__restrict__ peer_y, const float *__restrict__ raw,
            const float *__restrict__ next_norm, float *__restrict__ xn_out,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d,
            float *__restrict__ scratch, const uint8_t *__restrict__ dq4,
            int dK, int dN, const uint8_t *__restrict__ uq4,
            float *__restrict__ lo_raw, float *__restrict__ x_out,
            int8_t *__restrict__ xq, uint16_t *__restrict__ xd_out, Q81Block *__restrict__ xq81,
            int dim, float eps, float inv_hc)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            namespace cg = cooperative_groups;
            cg::grid_group grid = cg::this_grid();
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int stream = static_cast<int>(blockIdx.x) >> 4;
            const int bseg = static_cast<int>(blockIdx.x) & 15;
            __shared__ float red[16];
            const bool geom = static_cast<int>(blockIdx.x) < 64;
            float hv = 0.0f;
            float ss = 0.0f;
            if (geom)
            {
                if (tid < 128)
                {
                    const int i = bseg * 128 + tid;
                    const int idx = stream * dim + i;
                    const float wg = 2.0f * sigmoidf_dev(raw[stream] * inv_hc);
                    const float y = local_y[i] + load_peer_f32(peer_y + i);
                    hv = h[idx] + y * wg;
                    h[idx] = hv;
                    ss = hv * hv;
                }
                ss = warp_sum(ss);
                if (lane == 0 && warp < 4)
                    red[warp] = ss;
                __syncthreads();
                if (tid == 0)
                    scratch[stream * 16 + bseg] = red[0] + red[1] + red[2] + red[3];
            }
            grid.sync();
            if (geom && tid < 128)
            {
                float tot = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    tot += scratch[stream * 16 + j];
                const float iv = rsqrtf(tot / static_cast<float>(dim) + eps);
                const int i = bseg * 128 + tid;
                const float v = hv * iv * next_norm[stream * dim + i];
                xn_out[stream * dim + i] = v;
                const int b = bseg * 4 + warp;
                write_split_block_from_warp(v, lane, out_q + stream * dim + b * 32,
                                            out_d + stream * (dim / 32) + b);
            }
            grid.sync();
            // Stage 3: HC down GEMV (Q4_K).
            const int sb3 = lane & 7;
            const int g3 = (lane >> 3) & 3;
            float pval = 0.0f;
            __shared__ float part[16];
            if (gridDim.x >= 130)
            {
                const int row = static_cast<int>(blockIdx.x) * 2 + (warp >> 3);
                const int wgroup = warp & 7;
                if (row < dN)
                {
                    const int chunks = dK >> 8;
                    const int k = wgroup * 4 + g3;
                    const uint8_t *wrow = dq4 + static_cast<size_t>(row) * chunks * 144u;
                    const uint8_t *blk = wrow + static_cast<size_t>(k) * 144u;
                    const int b8 = k * 8 + sb3;
                    const int8_t *act = out_q + static_cast<size_t>(b8) * 32u;
                    const float d8 = half_bits_to_float(out_d[b8]);
                    const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb3, act, d8);
                    pval = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                                fmaf(qd.bias, d8 * static_cast<float>(qd.dsum), pval));
                    pval = warp_sum(pval);
                    if (lane == 0)
                        part[warp] = pval;
                }
                else if (lane == 0)
                {
                    part[warp] = 0.0f;
                }
                __syncthreads();
                if (lane == 0 && wgroup == 0)
                {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        tot += part[warp + w];
                    if (row < dN)
                        lo_raw[row] = tot;
                }
            }
            else
            {
                const int row = static_cast<int>(blockIdx.x) + (warp >> 2) * 65;
                const int quarter = warp & 3;
                if (row < dN)
                {
                    const int chunks = dK >> 8;
                    const uint8_t *wrow = dq4 + static_cast<size_t>(row) * chunks * 144u;
                    for (int k = quarter * 4 + g3; k < chunks; k += 16)
                    {
                        const uint8_t *blk = wrow + static_cast<size_t>(k) * 144u;
                        const int b8 = k * 8 + sb3;
                        const int8_t *act = out_q + static_cast<size_t>(b8) * 32u;
                        const float d8 = half_bits_to_float(out_d[b8]);
                        const Q4KBlockDot qd = q4k_block_dot_direct(blk, sb3, act, d8);
                        pval = fmaf(qd.scale * d8, static_cast<float>(qd.dot),
                                    fmaf(qd.bias, d8 * static_cast<float>(qd.dsum), pval));
                    }
                    pval = warp_sum(pval);
                    if (lane == 0)
                        part[warp] = pval;
                }
                else if (lane == 0)
                {
                    part[warp] = 0.0f;
                }
                __syncthreads();
                if (lane == 0 && quarter == 0)
                {
                    const int r = static_cast<int>(blockIdx.x) + (warp >> 2) * 65;
                    if (r < dN)
                        lo_raw[r] = part[warp] + part[warp + 1] + part[warp + 2] + part[warp + 3];
                }
            }
            grid.sync();
            // Stage 4: HC up Q4_K GEMV + finalize.
            __shared__ alignas(16) int8_t sq[256];
            __shared__ alignas(16) uint16_t sd[8];
            __shared__ float gate_s[128];
            if (geom)
            {
                if (tid < 256)
                {
                    const int w = tid >> 5;
                    const float z = lo_raw[tid] * 0.25f;
                    write_split_block_from_warp(z * sigmoidf_dev(z), lane, sq + w * 32, sd + w);
                }
                __syncthreads();
                const int sb = lane & 7;
                const int base8 = lane & 24;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass)
                {
                    const int row_id = pass * 64 + warp * 4 + (lane >> 3);
                    const int c = row_id >> 5;
                    const int dl = row_id & 31;
                    const int d = static_cast<int>(blockIdx.x) * 32 + dl;
                    const int ur = c * dim + d;
                    const uint4 *w = reinterpret_cast<const uint4 *>(
                        uq4 + static_cast<size_t>(ur) * 144u);
                    const uint4 *ap = reinterpret_cast<const uint4 *>(sq + sb * 32);
                    float acc;
                    q4_block_dot8(w, ap, half_bits_to_float(sd[sb]), sb, base8, acc);
#pragma unroll
                    for (int r = 4; r > 0; r >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, r, 8);
                    if (sb == 0)
                        gate_s[row_id] = acc;
                }
                __syncthreads();
                if (tid < 32)
                {
                    const int dd_i = static_cast<int>(blockIdx.x) * 32 + tid;
                    float v = 0.0f;
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc)
                        v += xn_out[cc * dim + dd_i] * sigmoidf_dev(gate_s[cc * 32 + tid]);
                    v *= 0.25f;
                    x_out[dd_i] = v;
                    write_split_block_from_warp(v, tid, xq + blockIdx.x * 32,
                                                xd_out + blockIdx.x);
                    if (xq81 != nullptr)
                        write_q8_block_from_warp(v, tid, xq81 + blockIdx.x);
                }
            }
#else
            (void)h; (void)local_y; (void)peer_y; (void)raw; (void)next_norm; (void)xn_out;
            (void)out_q; (void)out_d; (void)scratch; (void)dq4; (void)dK; (void)dN;
            (void)uq4; (void)lo_raw; (void)x_out; (void)xq; (void)xd_out; (void)xq81; (void)dim;
            (void)eps; (void)inv_hc;
#endif
        }

    } // namespace

    void hc_finalize_split(const float *xn, const float *gate, float *x_out, int8_t *x_q,
                           uint16_t *x_d, Q81 *x_q81, int hc, int dim, int device,
                           cudaStream_t stream)
    {
        if (dim <= 0 || (dim % 32) != 0)
            throw std::invalid_argument("hc_finalize_split: dim must be a multiple of 32");
        const int blocks = dim / 32;
        DeviceGuard guard(device, "hc_finalize_split");
        hc_finalize_split_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
            xn, gate, x_out, x_q, x_d, x_q81, hc, dim);
        QWEN4_CHECK(cudaGetLastError(), "hc_finalize_split launch", device);
    }

    void hc_write(float *h, const float *y, const float *raw, int hc, int dim, float inv_hc,
                  int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_write");
        hc_write_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(h, y, raw, hc, dim, inv_hc);
        QWEN4_CHECK(cudaGetLastError(), "hc_write launch", device);
    }

    void hc_update_norm(float *h, const float *local_y, const float *peer_y, const float *raw,
                        const float *next_norm, float *xn_out, int8_t *out_q, uint16_t *out_d,
                        int hc, int dim, float eps, float inv_hc, int device,
                        cudaStream_t stream, const int32_t *peer_flag, const int32_t *epoch)
    {
        DeviceGuard guard(device, "hc_update_norm");
        hc_update_norm_kernel<true><<<hc, 1024, 0, stream>>>(
            h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, hc, dim, eps, inv_hc,
            peer_flag, epoch);
        QWEN4_CHECK(cudaGetLastError(), "hc_update_norm launch", device);
    }

    void hc_update_norm_local(float *h, const float *local_y, const float *raw,
                              const float *next_norm, float *xn_out, int8_t *out_q,
                              uint16_t *out_d, int hc, int dim, float eps, float inv_hc,
                              int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_update_norm_local");
        hc_update_norm_kernel<false><<<hc, 1024, 0, stream>>>(
            h, local_y, nullptr, raw, next_norm, xn_out, out_q, out_d, hc, dim, eps, inv_hc,
            nullptr, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "hc_update_norm_local launch", device);
    }

    void hc_update_only(float *h, const float *local_y, const float *peer_y, const float *raw,
                        int hc, int dim, float inv_hc, int device, cudaStream_t stream,
                        const int32_t *peer_flag, const int32_t *epoch)
    {
        DeviceGuard guard(device, "hc_update_only");
        hc_update_only_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(h, local_y, peer_y, raw, hc,
                                                                    dim, inv_hc, peer_flag, epoch);
        QWEN4_CHECK(cudaGetLastError(), "hc_update_only launch", device);
    }

    void signal_flag(int32_t *flag, const int32_t *epoch, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "signal_flag");
        signal_flag_kernel<<<1, 32, 0, stream>>>(flag, epoch);
        QWEN4_CHECK(cudaGetLastError(), "signal_flag launch", device);
    }

    void hc_up_finalize_batch(const Q8Packed &w, const float *pre, int pre_stride,
                              const float *xn, float *x_out, int8_t *xq, uint16_t *xd_out,
                              Q81 *xq81, int dim, int T, int device, cudaStream_t stream)
    {
        (void)w; (void)pre; (void)pre_stride; (void)xn; (void)x_out; (void)xq; (void)xd_out;
        (void)xq81; (void)dim; (void)T; (void)device; (void)stream;
        throw std::logic_error("hc_up_finalize_batch: use split hc_up_act/hc gemm/hc_finalize");
    }

    void hc_update_norm_batch(float *h, const float *local_y, const float *peer_y,
                              const float *raw, const float *next_norm, float *xn_out,
                              int8_t *out_q, uint16_t *out_d, float *inv_out, int write_xn,
                              int T, int hc, int dim, float eps, float inv_hc, int raw_stride,
                              int raw_off, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_update_norm_batch");
        if (hc == 4)
        {
            if (write_xn)
                hc_update_norm_batch2_kernel<true><<<T, 256, 0, stream>>>(
                    h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, inv_out, T, hc,
                    dim, eps, inv_hc, raw_stride, raw_off);
            else
                hc_update_norm_batch2_kernel<false><<<T, 256, 0, stream>>>(
                    h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, inv_out, T, hc,
                    dim, eps, inv_hc, raw_stride, raw_off);
        }
        else
            hc_update_norm_batch_kernel<true><<<T * hc, 256, 0, stream>>>(
                h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, T, hc, dim, eps,
                inv_hc, raw_stride, raw_off);
        QWEN4_CHECK(cudaGetLastError(), "hc_update_norm_batch launch", device);
    }

    void hc_update_only_batch(float *h, const float *local_y, const float *peer_y,
                              const float *raw, int T, int hc, int dim, float inv_hc,
                              int raw_stride, int raw_off, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_update_only_batch");
        hc_update_only_batch_kernel<<<dim3((dim + 255) / 256, T), 256, 0, stream>>>(
            h, local_y, peer_y, raw, hc, dim, inv_hc, raw_stride, raw_off);
        QWEN4_CHECK(cudaGetLastError(), "hc_update_only_batch launch", device);
    }

    void hc_up_act_quant_batch(const float *lo_raw, int raw_stride, int8_t *act_q,
                               uint16_t *act_d, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_up_act_quant_batch");
        hc_up_act_quant_batch_kernel<<<dim3(8, T), 32, 0, stream>>>(lo_raw, raw_stride, act_q,
                                                                   act_d, T);
        QWEN4_CHECK(cudaGetLastError(), "hc_up_act_quant_batch launch", device);
    }

    void hc_finalize_batch(const float *pre, const float *xn, float *x_out, int8_t *xq,
                           uint16_t *xd_out, Q81 *xq81, int dim, int T, int device,
                           cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_finalize_batch");
        const dim3 grid(static_cast<unsigned>(dim / 32), static_cast<unsigned>((T + 7) / 8));
        hc_finalize_batch_kernel<<<grid, 256, 0, stream>>>(pre, xn, x_out, xq, xd_out, xq81,
                                                            dim, T);
        QWEN4_CHECK(cudaGetLastError(), "hc_finalize_batch launch", device);
    }

    void hc_finalize_norm_batch(const float *pre, const float *h, const float *inv_t,
                                const float *norm, float *x_out, int8_t *xq, uint16_t *xd_out,
                                Q81 *xq81, int dim, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "hc_finalize_norm_batch");
        const dim3 grid(static_cast<unsigned>(dim / 32), static_cast<unsigned>((T + 7) / 8));
        hc_finalize_norm_batch_kernel<<<grid, 256, 0, stream>>>(
            pre, h, inv_t, norm, x_out, xq, xd_out, reinterpret_cast<Q81Block *>(xq81), dim, T);
        QWEN4_CHECK(cudaGetLastError(), "hc_finalize_norm_batch launch", device);
    }


    void hc_update_read_fused(float *h, const float *local_y, const float *peer_y,
                              const float *raw, const float *next_norm, float *xn_out,
                              int8_t *out_q, uint16_t *out_d, float *scratch,
                              const Q8Packed &down, const uint8_t *down_q4, const Q8Packed &up,
                              float *lo_raw, float *x_out, int8_t *xq, uint16_t *xd_out, Q81 *xq81,
                              int hc, int dim, float eps, float inv_hc, int device,
                              cudaStream_t stream)
    {
        if (hc != 4 || dim != 2048 || up.q4 == nullptr || down.K != 8192 ||
            down_q4 == nullptr)
            throw std::invalid_argument("hc_update_read_fused: invalid shape");
        DeviceGuard guard(device, "hc_update_read_fused");
        const uint8_t *dq4 = down_q4;
        int dK = down.K;
        int dN = down.N;
        const uint8_t *uq4 = up.q4;
        Q81Block *xq81b = reinterpret_cast<Q81Block *>(xq81);
        void *args[] = {&h, &local_y, &peer_y, &raw, &next_norm, &xn_out, &out_q, &out_d,
                        &scratch, &dq4, &dK, &dN, &uq4, &lo_raw, &x_out, &xq, &xd_out,
                        &xq81b, &dim, &eps, &inv_hc};
        int maxb = 1;
        (void)cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &maxb, hc_update_read_fused_kernel, 512, 0);
        int nsm = 64;
        (void)cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device);
        const int ngrid = (maxb * nsm >= 130) ? 130 : 65;
        const dim3 grid(static_cast<unsigned>(ngrid));
        const dim3 block(512);
        QWEN4_CHECK(cudaLaunchCooperativeKernel(
                        reinterpret_cast<void *>(hc_update_read_fused_kernel), grid, block, args,
                        0, stream),
                    "hc_update_read_fused launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
