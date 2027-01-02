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

        template <bool WriteXn>
        __device__ __forceinline__ void hc_batch_reduce4(float (&ss)[4], float (&red)[4][8],
                                                         float (&inv)[4], int dim, float eps,
                                                         int tid, int lane, int warp, int t,
                                                         float *__restrict__ inv_out)
        {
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
        }

        __device__ __forceinline__ void hc_finalize_emit(float v, int t, int d, int dim, int lane,
                                                         int block_x, float *__restrict__ x_out,
                                                         int8_t *__restrict__ xq,
                                                         uint16_t *__restrict__ xd_out,
                                                         Q81Block *__restrict__ xq81)
        {
            const size_t tok = static_cast<size_t>(t);
            x_out[tok * dim + d] = v;
            write_split_block_from_warp(v, lane, xq + tok * dim + block_x * 32,
                                        xd_out + tok * (dim / 32) + block_x);
            if (xq81 != nullptr)
                write_q8_block_from_warp(v, lane, xq81 + tok * (dim / 32) + block_x);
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
                hc_batch_reduce4<WriteXn>(ss, red, inv, dim, eps, tid, lane, warp, t, inv_out);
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
            hc_batch_reduce4<WriteXn>(ss, red, inv, dim, eps, tid, lane, warp, t, inv_out);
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

        // Vectorized batch HC update + grouped RMSNorm + split Q8 for dim=2048.
        // Each thread owns two float4 chunks; a warp covers four 32-value
        // quantization blocks, so the per-block scale is reduced across an
        // 8-lane group and written as one packed int8x4 store per lane.
        template <bool WriteXn>
        __global__ void __launch_bounds__(256) hc_update_norm_batch2_vec_kernel(
            float *__restrict__ h, const float *__restrict__ local_y,
            const float *__restrict__ peer_y, const float *__restrict__ raw,
            const float *__restrict__ next_norm, float *__restrict__ xn_out,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d,
            float *__restrict__ inv_out, int T, int hc, int dim, float eps, float inv_hc,
            int raw_stride, int raw_off)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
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
            float hv[2][4][4];
#pragma unroll
            for (int v = 0; v < 2; ++v)
            {
                const int off = v * 1024 + tid * 4;
                const float4 lv = *reinterpret_cast<const float4 *>(ly + off);
                const float4 pv = __ldcv(reinterpret_cast<const float4 *>(py + off));
                const float ya[4] = {lv.x + pv.x, lv.y + pv.y, lv.z + pv.z, lv.w + pv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    float4 *hp = reinterpret_cast<float4 *>(
                        h + (static_cast<size_t>(t) * 4 + c) * dim + off);
                    const float4 hvs = *hp;
                    float4 out;
                    out.x = hvs.x + ya[0] * wg[c];
                    out.y = hvs.y + ya[1] * wg[c];
                    out.z = hvs.z + ya[2] * wg[c];
                    out.w = hvs.w + ya[3] * wg[c];
                    *hp = out;
                    hv[v][c][0] = out.x;
                    hv[v][c][1] = out.y;
                    hv[v][c][2] = out.z;
                    hv[v][c][3] = out.w;
                    ss[c] = fmaf(out.x, out.x, ss[c]);
                    ss[c] = fmaf(out.y, out.y, ss[c]);
                    ss[c] = fmaf(out.z, out.z, ss[c]);
                    ss[c] = fmaf(out.w, out.w, ss[c]);
                }
            }
            hc_batch_reduce4<WriteXn>(ss, red, inv, dim, eps, tid, lane, warp, t, inv_out);
            const int blocks = dim >> 5;
#pragma unroll
            for (int v = 0; v < 2; ++v)
            {
                const int off = v * 1024 + tid * 4;
                const int b = v * 32 + warp * 4 + (lane >> 3);
                const int lane8 = lane & 7;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const float4 nv = *reinterpret_cast<const float4 *>(
                        next_norm + static_cast<size_t>(c) * dim + off);
                    const size_t idx = (static_cast<size_t>(t) * 4 + c) * dim + off;
                    const float qf[4] = {
                        hv[v][c][0] * inv[c] * nv.x,
                        hv[v][c][1] * inv[c] * nv.y,
                        hv[v][c][2] * inv[c] * nv.z,
                        hv[v][c][3] * inv[c] * nv.w,
                    };
                    if constexpr (WriteXn)
                        *reinterpret_cast<float4 *>(xn_out + idx) =
                            make_float4(qf[0], qf[1], qf[2], qf[3]);
                    float amax = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])),
                                       fmaxf(fabsf(qf[2]), fabsf(qf[3])));
#pragma unroll
                    for (int sh = 1; sh < 8; sh <<= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh, 8));
                    float d = amax / 127.0f;
                    if (d > 65504.0f)
                        d = 65504.0f;
                    const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
                    int8_t q[4] = {0, 0, 0, 0};
                    if (amax > 0.0f)
                    {
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                        {
                            float x = rintf(qf[k] * inv_d);
                            x = fminf(fmaxf(x, -127.0f), 127.0f);
                            q[k] = static_cast<int8_t>(x);
                        }
                    }
                    const uint32_t packed =
                        (static_cast<uint32_t>(q[0]) & 0xffu) |
                        ((static_cast<uint32_t>(q[1]) & 0xffu) << 8) |
                        ((static_cast<uint32_t>(q[2]) & 0xffu) << 16) |
                        ((static_cast<uint32_t>(q[3]) & 0xffu) << 24);
                    *reinterpret_cast<uint32_t *>(out_q + idx) = packed;
                    if (lane8 == 0)
                        out_d[(static_cast<size_t>(t) * 4 + c) * blocks + b] =
                            float_to_half_bits(d);
                }
            }
            (void)hc;
#else
            (void)h; (void)local_y; (void)peer_y; (void)raw; (void)next_norm; (void)xn_out;
            (void)out_q; (void)out_d; (void)inv_out; (void)T; (void)hc; (void)dim; (void)eps;
            (void)inv_hc; (void)raw_stride; (void)raw_off;
#endif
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
            hc_finalize_emit(v, t, d, dim, lane, static_cast<int>(blockIdx.x), x_out, xq,
                             xd_out, xq81);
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
            hc_finalize_emit(v, t, d, dim, lane, static_cast<int>(blockIdx.x), x_out, xq,
                             xd_out, xq81);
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
            // Stage 4: HC up Q4_K GEMV + finalize. Split the 32-byte swiglu
            // activation blocks into two 128-byte planes so the two uint4
            // loads per lane are bank-conflict free; hoist the invariant
            // activation loads out of the two row passes.
            __shared__ alignas(16) int8_t sq0[128];
            __shared__ alignas(16) int8_t sq1[128];
            __shared__ alignas(16) uint16_t sd[8];
            __shared__ float gate_s[128];
            if (geom)
            {
                if (tid < 256)
                {
                    const int w = tid >> 5;
                    const float z = lo_raw[tid] * 0.25f;
                    const float v = z * sigmoidf_dev(z);
                    float amax = fabsf(v);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    float d = amax / 127.0f;
                    if (d > 65504.0f)
                        d = 65504.0f;
                    const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
                    int8_t q = 0;
                    if (amax > 0.0f)
                    {
                        float qf = rintf(v * inv_d);
                        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                        q = static_cast<int8_t>(qf);
                    }
                    if (lane < 16)
                        sq0[w * 16 + lane] = q;
                    else
                        sq1[w * 16 + (lane - 16)] = q;
                    if (lane == 0)
                        sd[w] = float_to_half_bits(d);
                }
                __syncthreads();
                const int sb = lane & 7;
                const uint4 a0 = *reinterpret_cast<const uint4 *>(sq0 + sb * 16);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(sq1 + sb * 16);
                const float d8 = half_bits_to_float(sd[sb]);
                const unsigned actw[8] = {a0.x, a0.y, a0.z, a0.w,
                                          a1.x, a1.y, a1.z, a1.w};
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
                    const uint4 header = __ldg(w);
                    const unsigned dm = header.x;
                    unsigned sc, mn;
                    q4k_decode_scales(header, sb, sc, mn);
                    const float d_w = half_bits_to_float(static_cast<uint16_t>(dm & 0xffffu));
                    const float dmin = half_bits_to_float(static_cast<uint16_t>(dm >> 16));
                    const uint4 qpacked = __ldg(w + 1 + sb);
                    const unsigned words[4] = {qpacked.x, qpacked.y, qpacked.z, qpacked.w};
                    int dot = 0, dsum = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const unsigned qlo = words[i] & 0x0f0f0f0fu;
                        const unsigned qhi = (words[i] >> 4) & 0x0f0f0f0fu;
                        const int av0 = static_cast<int>(actw[i]);
                        const int av1 = static_cast<int>(actw[i + 4]);
                        dot = __dp4a(static_cast<int>(qlo), av0, dot);
                        dot = __dp4a(static_cast<int>(qhi), av1, dot);
                        dsum = __dp4a(0x01010101, av0, dsum);
                        dsum = __dp4a(0x01010101, av1, dsum);
                    }
                    const float scale = d_w * static_cast<float>(sc);
                    const float bias = -dmin * static_cast<float>(mn);
                    float acc = fmaf(scale * d8, static_cast<float>(dot),
                                     bias * d8 * static_cast<float>(dsum));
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

        // Fused HC-up Q8_0 TC GEMM (K=256, N=4*dim) + sigmoid/finalize + Q8/Q8_1
        // quantization. One CTA covers 24 tokens x 64 dims; each warp computes one
        // 16-dim slice across all four HC channels sequentially, then the warp's
        // values are transposed through shared memory for coalesced quantized writes.
        template <bool NormMode, bool UseQuant, bool WriteX>
        __global__ void __launch_bounds__(128, 7) hc_up_finalize_tc_batch_kernel(
            const uint8_t *__restrict__ wtc, const int8_t *__restrict__ act_q,
            const uint16_t *__restrict__ act_d, const float *__restrict__ h,
            const float *__restrict__ inv_t, const float *__restrict__ norm,
            const float *__restrict__ xn, float *__restrict__ x_out,
            int8_t *__restrict__ xq, uint16_t *__restrict__ xd_out,
            Q81Block *__restrict__ xq81, int dim, int T,
            const int8_t *__restrict__ qxn, const uint16_t *__restrict__ dxn)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int XQ_STRIDE = 256;
            constexpr int VSTRIDE = 66;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int token_base = static_cast<int>(blockIdx.x) * 24;
            const int d_base = static_cast<int>(blockIdx.y) * 64;
            __shared__ __align__(16) union
            {
                int8_t xq[24 * XQ_STRIDE];
                float v[24 * VSTRIDE];
            } sm;
            __shared__ __align__(16) float s_dx[8 * 24];
            for (int idx = tid; idx < 24 * 8; idx += 128)
            {
                const int t_loc = idx >> 3;
                const int b = idx & 7;
                const int bs = (b + t_loc) & 7;
                const int t_glob = token_base + t_loc;
                uint4 *dst = reinterpret_cast<uint4 *>(sm.xq + t_loc * XQ_STRIDE + bs * 32);
                if (t_glob < T)
                {
                    const int8_t *src = act_q + static_cast<size_t>(t_glob) * 256u +
                                        static_cast<size_t>(b) * 32u;
                    const uint4 a = *reinterpret_cast<const uint4 *>(src);
                    const uint4 c = *reinterpret_cast<const uint4 *>(src + 16);
                    dst[0] = make_uint4(a.x, c.x, a.y, c.y);
                    dst[1] = make_uint4(a.z, c.z, a.w, c.w);
                    s_dx[b * 24 + t_loc] =
                        half_bits_to_float(act_d[static_cast<size_t>(t_glob) * 8u + b]);
                }
                else
                {
                    dst[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst[1] = make_uint4(0u, 0u, 0u, 0u);
                    s_dx[b * 24 + t_loc] = 0.0f;
                }
            }
            __syncthreads();
            float vout[3][4];
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    vout[nt][j] = 0.0f;
            const int wd = warp;
            const int dloc0 = wd * 16 + g;
            const int dloc1 = dloc0 + 8;
            for (int c = 0; c < 4; ++c)
            {
                float pre[3][4];
#pragma unroll
                for (int nt = 0; nt < 3; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        pre[nt][j] = 0.0f;
                const int rt = c * 128 + static_cast<int>(blockIdx.y) * 4 + wd;
                for (int b = 0; b < 8; ++b)
                {
                    const uint8_t *wblk =
                        wtc + (static_cast<size_t>(rt) * 8u + static_cast<size_t>(b)) * 544u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(wblk + lane * 4);
                    const uint32_t a1 =
                        *reinterpret_cast<const uint32_t *>(wblk + 128 + lane * 4);
                    const uint32_t a2 =
                        *reinterpret_cast<const uint32_t *>(wblk + 256 + lane * 4);
                    const uint32_t a3 =
                        *reinterpret_cast<const uint32_t *>(wblk + 384 + lane * 4);
                    const uint32_t ds_pair =
                        *reinterpret_cast<const uint32_t *>(wblk + 512 + g * 4);
                    const float dw0 =
                        half_bits_to_float(static_cast<uint16_t>(ds_pair & 0xffffu));
                    const float dw1 =
                        half_bits_to_float(static_cast<uint16_t>(ds_pair >> 16));
                    const int bsw = (b + g) & 7;
                    const int8_t *xbase = sm.xq + g * XQ_STRIDE + bsw * 32 + tig * 8;
#pragma unroll
                    for (int nt = 0; nt < 3; ++nt)
                    {
                        const uint2 xv = *reinterpret_cast<const uint2 *>(
                            xbase + nt * 8 * XQ_STRIDE);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, a0, a1, a2, a3, xv.x, xv.y);
                        const int t0 = nt * 8 + 2 * tig;
                        const float2 dx =
                            *reinterpret_cast<const float2 *>(&s_dx[b * 24 + t0]);
                        pre[nt][0] =
                            fmaf(dw0 * dx.x, static_cast<float>(d[0]), pre[nt][0]);
                        pre[nt][1] =
                            fmaf(dw0 * dx.y, static_cast<float>(d[1]), pre[nt][1]);
                        pre[nt][2] =
                            fmaf(dw1 * dx.x, static_cast<float>(d[2]), pre[nt][2]);
                        pre[nt][3] =
                            fmaf(dw1 * dx.y, static_cast<float>(d[3]), pre[nt][3]);
                    }
                }
                const int d0 = d_base + dloc0;
                const int d1 = d_base + dloc1;
#pragma unroll
                for (int nt = 0; nt < 3; ++nt)
                {
                    const int t0 = token_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < T)
                    {
                        float x0, x1;
                        const size_t base = static_cast<size_t>(t0 * 4 + c) *
                                            static_cast<size_t>(dim);
                        if constexpr (NormMode)
                        {
                            if constexpr (UseQuant)
                            {
                                const size_t blk =
                                    static_cast<size_t>(t0 * 4 + c) *
                                        static_cast<size_t>(dim >> 5) +
                                    static_cast<size_t>(d0 >> 5);
                                const float qs = half_bits_to_float(dxn[blk]);
                                x0 = static_cast<float>(qxn[base + d0]) * qs;
                                x1 = static_cast<float>(qxn[base + d1]) * qs;
                            }
                            else
                            {
                                const float invc = inv_t[static_cast<size_t>(t0) * 4u + c];
                                x0 = h[base + d0] * invc *
                                     norm[static_cast<size_t>(c) * dim + d0];
                                x1 = h[base + d1] * invc *
                                     norm[static_cast<size_t>(c) * dim + d1];
                            }
                        }
                        else
                        {
                            x0 = xn[base + d0];
                            x1 = xn[base + d1];
                        }
                        vout[nt][0] += x0 * sigmoidf_dev(pre[nt][0]);
                        vout[nt][2] += x1 * sigmoidf_dev(pre[nt][2]);
                    }
                    if (t1 < T)
                    {
                        float x0, x1;
                        const size_t base = static_cast<size_t>(t1 * 4 + c) *
                                            static_cast<size_t>(dim);
                        if constexpr (NormMode)
                        {
                            if constexpr (UseQuant)
                            {
                                const size_t blk =
                                    static_cast<size_t>(t1 * 4 + c) *
                                        static_cast<size_t>(dim >> 5) +
                                    static_cast<size_t>(d0 >> 5);
                                const float qs = half_bits_to_float(dxn[blk]);
                                x0 = static_cast<float>(qxn[base + d0]) * qs;
                                x1 = static_cast<float>(qxn[base + d1]) * qs;
                            }
                            else
                            {
                                const float invc = inv_t[static_cast<size_t>(t1) * 4u + c];
                                x0 = h[base + d0] * invc *
                                     norm[static_cast<size_t>(c) * dim + d0];
                                x1 = h[base + d1] * invc *
                                     norm[static_cast<size_t>(c) * dim + d1];
                            }
                        }
                        else
                        {
                            x0 = xn[base + d0];
                            x1 = xn[base + d1];
                        }
                        vout[nt][1] += x0 * sigmoidf_dev(pre[nt][1]);
                        vout[nt][3] += x1 * sigmoidf_dev(pre[nt][3]);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
            {
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                sm.v[t0 * VSTRIDE + dloc0] = vout[nt][0] * 0.25f;
                sm.v[t1 * VSTRIDE + dloc0] = vout[nt][1] * 0.25f;
                sm.v[t0 * VSTRIDE + dloc1] = vout[nt][2] * 0.25f;
                sm.v[t1 * VSTRIDE + dloc1] = vout[nt][3] * 0.25f;
            }
            __syncthreads();
            for (int task = warp; task < 48; task += 4)
            {
                const int t_loc = task >> 1;
                const int hb = task & 1;
                const int t_glob = token_base + t_loc;
                if (t_glob >= T)
                    continue;
                const float v = sm.v[t_loc * VSTRIDE + hb * 32 + lane];
                const int dblock = d_base + hb * 32;
                if constexpr (WriteX)
                    x_out[static_cast<size_t>(t_glob) * dim + dblock + lane] = v;
                const int blk_index = static_cast<int>(blockIdx.y) * 2 + hb;
                write_split_block_from_warp(
                    v, lane, xq + static_cast<size_t>(t_glob) * dim + dblock,
                    xd_out + static_cast<size_t>(t_glob) * (dim / 32) + blk_index);
                if (xq81 != nullptr)
                    write_q8_block_from_warp(
                        v, lane,
                        xq81 + static_cast<size_t>(t_glob) * (dim / 32) + blk_index);
            }
#else
            (void)wtc; (void)act_q; (void)act_d; (void)h; (void)inv_t; (void)norm;
            (void)xn; (void)x_out; (void)xq; (void)xd_out; (void)xq81; (void)dim; (void)T;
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
        if (hc == 4 && dim == 2048)
        {
            if (write_xn)
                hc_update_norm_batch2_vec_kernel<true><<<T, 256, 0, stream>>>(
                    h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, inv_out, T, hc,
                    dim, eps, inv_hc, raw_stride, raw_off);
            else
                hc_update_norm_batch2_vec_kernel<false><<<T, 256, 0, stream>>>(
                    h, local_y, peer_y, raw, next_norm, xn_out, out_q, out_d, inv_out, T, hc,
                    dim, eps, inv_hc, raw_stride, raw_off);
        }
        else if (hc == 4)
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


    void hc_up_finalize_tc_batch(const Q8Packed &w, const int8_t *act_q,
                                 const uint16_t *act_d, const float *h, const float *inv_t,
                                 const float *norm, const float *xn, bool norm_mode,
                                 float *x_out, int8_t *xq, uint16_t *xd_out, Q81 *xq81,
                                 int dim, int T, int device, cudaStream_t stream,
                                 const int8_t *qxn, const uint16_t *dxn, bool write_x)
    {
        if (w.K != kHcRank || w.N != 4 * dim || w.tc == nullptr || (dim % 64) != 0 || T <= 0)
            throw std::invalid_argument("hc_up_finalize_tc_batch: invalid shape");
        DeviceGuard guard(device, "hc_up_finalize_tc_batch");
        const dim3 grid(static_cast<unsigned>((T + 23) / 24), static_cast<unsigned>(dim / 64));
        Q81Block *xq81b = reinterpret_cast<Q81Block *>(xq81);
        if (norm_mode)
        {
            if (qxn != nullptr && dxn != nullptr)
            {
                if (write_x)
                    hc_up_finalize_tc_batch_kernel<true, true, true><<<grid, 128, 0, stream>>>(
                        w.tc, act_q, act_d, h, inv_t, norm, xn, x_out, xq, xd_out, xq81b, dim, T,
                        qxn, dxn);
                else
                    hc_up_finalize_tc_batch_kernel<true, true, false><<<grid, 128, 0, stream>>>(
                        w.tc, act_q, act_d, h, inv_t, norm, xn, x_out, xq, xd_out, xq81b, dim, T,
                        qxn, dxn);
            }
            else
                hc_up_finalize_tc_batch_kernel<true, false, true><<<grid, 128, 0, stream>>>(
                    w.tc, act_q, act_d, h, inv_t, norm, xn, x_out, xq, xd_out, xq81b, dim, T,
                    qxn, dxn);
        }
        else
            hc_up_finalize_tc_batch_kernel<false, false, true><<<grid, 128, 0, stream>>>(
                w.tc, act_q, act_d, h, inv_t, norm, xn, x_out, xq, xd_out, xq81b, dim, T,
                qxn, dxn);
        QWEN4_CHECK(cudaGetLastError(), "hc_up_finalize_tc_batch launch", device);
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
