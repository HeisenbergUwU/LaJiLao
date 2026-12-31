// Cascade-3 tensor-parallel kernels (sm_75): sharded weight repack, per-rank
// Mamba2/attention variants, cross-GPU allreduce flags, and half-logit argmax.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        // ---------------- sharded weight repack ----------------
        // mode 0: contiguous row slice [row_start, row_start+n_rows_shard) per expert
        // mode 1: row gather via row_map (experts must be 1)
        // mode 2: K-block slice [block_off, block_off+nb_shard) per row
        __device__ __forceinline__ int64_t shard_src_row(
            int mode, int ex, int row, int n_rows_full, int row_start,
            const int32_t *row_map)
        {
            if (mode == 0)
                return static_cast<int64_t>(ex) * n_rows_full + row_start + row;
            if (mode == 1)
                return row_map ? row_map[row] : row;
            return static_cast<int64_t>(ex) * n_rows_full + row;
        }

        __global__ void __launch_bounds__(256) repack_q5_0_shard_kernel(
            const uint8_t *__restrict__ raw, uint16_t *__restrict__ d,
            uint32_t *__restrict__ qh, uint8_t *__restrict__ qs,
            int n_rows_full, int n_rows_shard, int nb_full, int nb_shard,
            int experts, int mode, int row_start, int block_off,
            const int32_t *__restrict__ row_map)
        {
            const int64_t gid =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total =
                static_cast<int64_t>(experts) * n_rows_shard * nb_shard;
            if (gid >= total)
                return;
            const int b = static_cast<int>(gid % nb_shard);
            const int64_t t = gid / nb_shard;
            const int row = static_cast<int>(t % n_rows_shard);
            const int ex = static_cast<int>(t / n_rows_shard);
            const int64_t srow = shard_src_row(mode, ex, row, n_rows_full, row_start, row_map);
            const int sblk = (mode == 2) ? (block_off + b) : b;
            const uint8_t *src =
                raw + (srow * nb_full + sblk) * static_cast<int64_t>(kQ5BlockBytes);
            const uint16_t dv = load_u16_unaligned(src);
            const uint32_t hv = load_u32_unaligned(src + 2);
            const uint4 qv = make_uint4(
                load_u32_unaligned(src + 6), load_u32_unaligned(src + 10),
                load_u32_unaligned(src + 14), load_u32_unaligned(src + 18));
            d[gid] = dv;
            qh[gid] = hv;
            *reinterpret_cast<uint4 *>(qs + gid * 16) = qv;
        }

        __global__ void __launch_bounds__(256) repack_q8_0_shard_kernel(
            const uint8_t *__restrict__ raw, int8_t *__restrict__ q,
            uint16_t *__restrict__ d8, int n_rows_full, int n_rows_shard,
            int nb_full, int nb_shard, int experts, int mode, int row_start,
            int block_off, const int32_t *__restrict__ row_map)
        {
            const int64_t gid =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total =
                static_cast<int64_t>(experts) * n_rows_shard * nb_shard;
            if (gid >= total)
                return;
            const int b = static_cast<int>(gid % nb_shard);
            const int64_t t = gid / nb_shard;
            const int row = static_cast<int>(t % n_rows_shard);
            const int ex = static_cast<int>(t / n_rows_shard);
            const int64_t srow = shard_src_row(mode, ex, row, n_rows_full, row_start, row_map);
            const int sblk = (mode == 2) ? (block_off + b) : b;
            const uint8_t *src =
                raw + (srow * nb_full + sblk) * static_cast<int64_t>(kQ8BlockBytes);
            d8[gid] = load_u16_unaligned(src);
            const uint4 q0 = make_uint4(
                load_u32_unaligned(src + 2), load_u32_unaligned(src + 6),
                load_u32_unaligned(src + 10), load_u32_unaligned(src + 14));
            const uint4 q1 = make_uint4(
                load_u32_unaligned(src + 18), load_u32_unaligned(src + 22),
                load_u32_unaligned(src + 26), load_u32_unaligned(src + 30));
            uint4 *dst = reinterpret_cast<uint4 *>(q + gid * 32);
            dst[0] = q0;
            dst[1] = q1;
        }

        // ---------------- TP Mamba2 decode ----------------
        __global__ void __launch_bounds__(512) mamba_ssm_step_tp_kernel(
            const float *__restrict__ conv_out, const float *__restrict__ dt_raw,
            const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
            const float *__restrict__ ssm_d, float *__restrict__ state,
            float *__restrict__ yraw, int heads, int groups, int inner,
            int conv_dim, int state_dim, int head_dim)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int state_chunks = state_dim / 16;
            const int q = tid / head_dim;
            const int d = tid % head_dim;
            if (q >= state_chunks || d >= head_dim)
                return;
            const float dt_pre = dt_raw[h] + dt_bias[h];
            const float dt = dt_pre > 20.0f ? dt_pre : log1pf(expf(dt_pre));
            const float dA = expf(dt * ssm_a[h]);
            const int g = h / (heads / groups);
            const float *B = conv_out + inner + g * state_dim;
            const float *C = conv_out + inner + groups * state_dim + g * state_dim;
            const float xv = conv_out[h * head_dim + d];
            const float scaled_x = dt * xv;
            const int n0 = q * 16;
            float *st = state +
                        (static_cast<size_t>(h) * state_dim + n0) * head_dim + d;
            float ydot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                const float s = fmaf(st[static_cast<size_t>(i) * head_dim], dA,
                                     scaled_x * B[n0 + i]);
                st[static_cast<size_t>(i) * head_dim] = s;
                ydot = fmaf(s, C[n0 + i], ydot);
            }
            extern __shared__ float sy[];
            sy[q * head_dim + d] = ydot;
            __syncthreads();
            if (q == 0)
            {
                float total = 0.0f;
                for (int c = 0; c < state_chunks; ++c)
                    total += sy[c * head_dim + d];
                yraw[h * head_dim + d] = fmaf(ssm_d[h], xv, total);
            }
            (void)conv_dim;
        }

        // ---------------- TP Mamba2 prefill ----------------
        __global__ void __launch_bounds__(256) mamba_scan_seq_tp_split_kernel(
            const float *__restrict__ conv_out, const float *__restrict__ dt_raw,
            int dt_stride, const float *__restrict__ dt_bias,
            const float *__restrict__ ssm_a, const float *__restrict__ ssm_d,
            float *__restrict__ state, float *__restrict__ partial, int T,
            int heads, int groups, int inner, int conv_dim, int state_dim,
            int head_dim)
        {
            constexpr int kBlk = 16;
            __shared__ float sh_B[kBlk][kMambaState];
            __shared__ float sh_C[kBlk][kMambaState];
            __shared__ float sh_y[kBlk][4][kMambaHeadDim];
            __shared__ float sh_dt[kBlk][2];
            const int h = static_cast<int>(blockIdx.x) >> 1;
            const int half = static_cast<int>(blockIdx.x) & 1;
            const int tid = static_cast<int>(threadIdx.x);
            if (state_dim != kMambaState || head_dim != kMambaHeadDim)
                return;
            const int q = tid >> 6;
            const int d = tid & 63;
            const int n_base = half * 64 + q * 16;
            float st[16];
            float *gst = state +
                         (static_cast<size_t>(h) * state_dim + n_base) * head_dim + d;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                st[i] = gst[i * head_dim];
            const int g = h / (heads / groups);
            const float d_bias = dt_bias[h];
            const float a = ssm_a[h];
            const float dskip = ssm_d[h];
            const size_t partial_t_stride =
                static_cast<size_t>(heads) * 2 * head_dim;
            for (int tb = 0; tb < T; tb += kBlk)
            {
                const int nblk = min(kBlk, T - tb);
                for (int idx = tid; idx < nblk * state_dim; idx += 256)
                {
                    const int tt = idx / state_dim;
                    const int n = idx - tt * state_dim;
                    const float *conv_t =
                        conv_out + static_cast<size_t>(tb + tt) * conv_dim;
                    sh_B[tt][n] = conv_t[inner + g * state_dim + n];
                    sh_C[tt][n] =
                        conv_t[inner + groups * state_dim + g * state_dim + n];
                }
                if (tid < nblk)
                {
                    const float dt_pre =
                        dt_raw[static_cast<size_t>(tb + tid) * dt_stride + h] +
                        d_bias;
                    const float dt = dt_pre > 20.0f ? dt_pre : log1pf(expf(dt_pre));
                    sh_dt[tid][0] = dt;
                    sh_dt[tid][1] = expf(dt * a);
                }
                __syncthreads();
                for (int tt = 0; tt < nblk; ++tt)
                {
                    const float dt = sh_dt[tt][0];
                    const float dA = sh_dt[tt][1];
                    const float *conv_t =
                        conv_out + static_cast<size_t>(tb + tt) * conv_dim;
                    const float xv = conv_t[h * head_dim + d];
                    const float sx = dt * xv;
                    float ydot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                    {
                        const int n = n_base + i;
                        st[i] = fmaf(st[i], dA, sx * sh_B[tt][n]);
                        ydot = fmaf(st[i], sh_C[tt][n], ydot);
                    }
                    sh_y[tt][q][d] = ydot;
                }
                __syncthreads();
                if (q == 0)
                {
                    for (int tt = 0; tt < nblk; ++tt)
                    {
                        const float total = sh_y[tt][0][d] + sh_y[tt][1][d] +
                                            sh_y[tt][2][d] + sh_y[tt][3][d];
                        partial[static_cast<size_t>(tb + tt) * partial_t_stride +
                                (static_cast<size_t>(h) * 2 + half) * head_dim + d] =
                            total;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                gst[i * head_dim] = st[i];
        }

        __global__ void __launch_bounds__(256) mamba_scan_seq_tp_reduce_kernel(
            const float *__restrict__ conv_out, const float *__restrict__ partial,
            const float *__restrict__ ssm_d, float *__restrict__ yraw, int64_t total,
            int heads, int inner, int conv_dim, int head_dim)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (idx >= total)
                return;
            const int t = static_cast<int>(idx / inner);
            const int rem = static_cast<int>(idx - static_cast<int64_t>(t) * inner);
            const int h = rem / head_dim;
            const int d = rem - h * head_dim;
            const size_t partial_t_stride = static_cast<size_t>(heads) * 2 * head_dim;
            const size_t base = static_cast<size_t>(t) * partial_t_stride +
                                (static_cast<size_t>(h) * 2) * head_dim + d;
            const float y0 = partial[base];
            const float y1 = partial[base + head_dim];
            const float xv = conv_out[static_cast<size_t>(t) * conv_dim + h * head_dim + d];
            yraw[idx] = fmaf(ssm_d[h], xv, y0 + y1);
        }

        // ---------------- TP attention ----------------
        __global__ void __launch_bounds__(256) attn_write_kv_half_tp_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache,
            const int32_t *__restrict__ pos_dev, int pos, int kv_dim)
        {
            if (pos_dev)
                pos = *pos_dev;
            const int i = static_cast<int>(threadIdx.x);
            if (i < kv_dim)
            {
                const size_t off = static_cast<size_t>(pos) * kv_dim + i;
                k_cache[off] = __half_as_ushort(__float2half_rn(kraw[i]));
                v_cache[off] = __half_as_ushort(__float2half_rn(vraw[i]));
            }
        }

        __global__ void __launch_bounds__(256) attn_write_kv_batch_half_tp_kernel(
            const float *__restrict__ kraw, const float *__restrict__ vraw,
            uint16_t *__restrict__ k_cache, uint16_t *__restrict__ v_cache,
            int pos0, int T, int kv_dim)
        {
            const int64_t total = static_cast<int64_t>(T) * kv_dim;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (idx >= total)
                return;
            const int64_t t = idx / kv_dim;
            const int i = static_cast<int>(idx % kv_dim);
            const size_t dst = static_cast<size_t>(pos0 + t) * kv_dim + i;
            k_cache[dst] = __half_as_ushort(__float2half_rn(kraw[idx]));
            v_cache[dst] = __half_as_ushort(__float2half_rn(vraw[idx]));
        }

        // ---------------- TP sync / allreduce / argmax ----------------
        __device__ __forceinline__ int32_t tp_epoch(const int32_t *epoch_dev,
                                                    int32_t epoch_scalar)
        {
            if (epoch_dev)
                return *reinterpret_cast<const volatile int32_t *>(epoch_dev);
            return epoch_scalar;
        }

        __device__ __forceinline__ void tp_wait_peer(const int32_t *peer_flag,
                                                     int32_t epoch)
        {
            if (!peer_flag)
                return;
            if (threadIdx.x == 0)
            {
                volatile int32_t *f = const_cast<volatile int32_t *>(peer_flag);
                while (*f < epoch)
                {
                }
                __threadfence_system();
            }
            __syncthreads();
        }

        __global__ void tp_signal_flag_kernel(int32_t *flag, const int32_t *epoch_dev,
                                              int32_t epoch_scalar)
        {
            if (threadIdx.x == 0)
            {
                const int32_t e = tp_epoch(epoch_dev, epoch_scalar);
                __threadfence_system();
                *reinterpret_cast<volatile int32_t *>(flag) = e;
            }
        }

        __global__ void tp_wait_flag_kernel(const int32_t *peer_flag,
                                            const int32_t *epoch_dev,
                                            int32_t epoch_scalar)
        {
            if (threadIdx.x == 0)
            {
                const int32_t e = tp_epoch(epoch_dev, epoch_scalar);
                if (peer_flag)
                {
                    volatile int32_t *f = const_cast<volatile int32_t *>(peer_flag);
                    while (*f < e)
                    {
                    }
                    __threadfence_system();
                }
            }
        }

        __global__ void __launch_bounds__(256) tp_allreduce_residual_kernel(
            float *__restrict__ h, const float *__restrict__ local_delta,
            const float *__restrict__ peer_delta, int n,
            const int32_t *__restrict__ peer_flag, const int32_t *epoch_dev,
            int32_t epoch_scalar)
        {
            tp_wait_peer(peer_flag, tp_epoch(epoch_dev, epoch_scalar));
            const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            if (i < n)
                h[i] = h[i] + local_delta[i] + __ldcv(peer_delta + i);
        }

        __global__ void __launch_bounds__(1024) tp_reduce_rmsnorm_q8_1_kernel(
            float *__restrict__ h, const float *__restrict__ local_delta,
            const float *__restrict__ peer_delta, const float *__restrict__ norm_w,
            float *__restrict__ xnorm, Q81 *__restrict__ out_q, int n, float eps,
            const float *__restrict__ extra_local, const float *__restrict__ extra_peer,
            const int32_t *__restrict__ peer_flag, const int32_t *epoch_dev,
            int32_t epoch_scalar)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float red[32];
            const float4 *h4p = reinterpret_cast<const float4 *>(h);
            const float4 *ld4p = reinterpret_cast<const float4 *>(local_delta);
            const float4 *peer4p = reinterpret_cast<const float4 *>(peer_delta);
            const float4 *exl4p = reinterpret_cast<const float4 *>(extra_local);
            const float4 *exp4p = reinterpret_cast<const float4 *>(extra_peer);
            float4 *h4w = reinterpret_cast<float4 *>(h);
            float4 *xn4w = reinterpret_cast<float4 *>(xnorm);
            const float4 *w4p = reinterpret_cast<const float4 *>(norm_w);
            const int groups = n / 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tid < groups)
            {
                const float4 hh = h4p[tid];
                const float4 ld = ld4p[tid];
                v.x = hh.x + ld.x;
                v.y = hh.y + ld.y;
                v.z = hh.z + ld.z;
                v.w = hh.w + ld.w;
                if (exl4p)
                {
                    const float4 el = exl4p[tid];
                    v.x += el.x;
                    v.y += el.y;
                    v.z += el.z;
                    v.w += el.w;
                }
            }
            tp_wait_peer(peer_flag, tp_epoch(epoch_dev, epoch_scalar));
            float ss = 0.0f;
            if (tid < groups)
            {
                float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (peer4p)
                    pv = __ldcv(peer4p + tid);
                if (exp4p)
                {
                    const float4 ep = __ldcv(exp4p + tid);
                    pv.x += ep.x;
                    pv.y += ep.y;
                    pv.z += ep.z;
                    pv.w += ep.w;
                }
                v.x += pv.x;
                v.y += pv.y;
                v.z += pv.z;
                v.w += pv.w;
                h4w[tid] = v;
                ss = fmaf(v.x, v.x, ss);
                ss = fmaf(v.y, v.y, ss);
                ss = fmaf(v.z, v.z, ss);
                ss = fmaf(v.w, v.w, ss);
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
                for (int i = 0; i < 32; ++i)
                    total += red[i];
                inv_s = rsqrtf(total / static_cast<float>(n) + eps);
            }
            __syncthreads();
            if (tid >= groups)
                return;
            const float inv = inv_s;
            const float4 wv = w4p[tid];
            const float4 x =
                make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z,
                            v.w * inv * wv.w);
            xn4w[tid] = x;
            const int lane8 = lane & 7;
            float amax =
                fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
            auto qf = [&](float val)
            {
                if (amax <= 0.0f)
                    return 0;
                float q = rintf(val * inv_d);
                q = fminf(fmaxf(q, -127.0f), 127.0f);
                return static_cast<int>(q);
            };
            const int qx = qf(x.x), qy = qf(x.y), qz = qf(x.z), qw = qf(x.w);
            const uint32_t packed =
                static_cast<uint32_t>(qx & 0xff) | (static_cast<uint32_t>(qy & 0xff) << 8) |
                (static_cast<uint32_t>(qz & 0xff) << 16) |
                (static_cast<uint32_t>(qw & 0xff) << 24);
            int sum = qx + qy + qz + qw;
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            const int block = (warp * 32 + lane - lane8) / 8;
            Q81 *dst = out_q + block;
            reinterpret_cast<uint32_t *>(dst->qs)[lane8] = packed;
            if (lane8 == 0)
            {
                dst->d = f32_to_f16_bits(d);
                const float s = d * static_cast<float>(sum);
                dst->s = f32_to_f16_bits(fminf(fmaxf(s, -65504.0f), 65504.0f));
            }
            (void)xn4w;
        }

        __global__ void __launch_bounds__(256) tp_add_batch_kernel(
            float *__restrict__ h, const float *__restrict__ local_delta,
            const float *__restrict__ peer_delta, int64_t n)
        {
            const int64_t i4 =
                static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
            const int64_t n4 = n >> 2;
            if (i4 < n4)
            {
                float4 hv = reinterpret_cast<float4 *>(h)[i4];
                const float4 lv = reinterpret_cast<const float4 *>(local_delta)[i4];
                const float4 pv =
                    __ldcv(reinterpret_cast<const float4 *>(peer_delta) + i4);
                hv.x = hv.x + lv.x + pv.x;
                hv.y = hv.y + lv.y + pv.y;
                hv.z = hv.z + lv.z + pv.z;
                hv.w = hv.w + lv.w + pv.w;
                reinterpret_cast<float4 *>(h)[i4] = hv;
            }
        }

        __global__ void __launch_bounds__(256) argmax_f32_val_kernel(
            const float *__restrict__ x, int n, float *__restrict__ out_val,
            int32_t *__restrict__ out_idx)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float best = -INFINITY;
            int best_i = 0;
            for (int i = tid; i < n; i += 256)
            {
                const float v = x[i];
                if (v > best || (v == best && i < best_i))
                {
                    best = v;
                    best_i = i;
                }
            }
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
            __shared__ float sv[8];
            __shared__ int32_t si[8];
            if (lane == 0)
            {
                sv[warp] = best;
                si[warp] = best_i;
            }
            __syncthreads();
            if (tid == 0)
            {
                float bv = sv[0];
                int bi = si[0];
                for (int w = 1; w < 8; ++w)
                {
                    if (sv[w] > bv || (sv[w] == bv && si[w] < bi))
                    {
                        bv = sv[w];
                        bi = si[w];
                    }
                }
                *out_val = bv;
                *out_idx = bi;
            }
        }
    } // namespace

    void repack_q5_0_shard_device(const void *raw, uint8_t *d, uint8_t *qh, uint8_t *qs,
                                  int n_rows_full, int n_rows_shard, int nb_full,
                                  int nb_shard, int experts, int mode, int row_start,
                                  int block_off, const int32_t *row_map, int device,
                                  cudaStream_t stream)
    {
        const int64_t total =
            static_cast<int64_t>(experts) * n_rows_shard * nb_shard;
        const unsigned grid = static_cast<unsigned>((total + 255) / 256);
        set_device(device);
        repack_q5_0_shard_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), reinterpret_cast<uint16_t *>(d),
            reinterpret_cast<uint32_t *>(qh), qs, n_rows_full, n_rows_shard, nb_full,
            nb_shard, experts, mode, row_start, block_off, row_map);
        check_launch(cudaGetLastError(), "repack_q5_0_shard_device", device);
    }

    void repack_q8_0_shard_device(const void *raw, int8_t *q, uint16_t *d8,
                                  int n_rows_full, int n_rows_shard, int nb_full,
                                  int nb_shard, int experts, int mode, int row_start,
                                  int block_off, const int32_t *row_map, int device,
                                  cudaStream_t stream)
    {
        const int64_t total =
            static_cast<int64_t>(experts) * n_rows_shard * nb_shard;
        const unsigned grid = static_cast<unsigned>((total + 255) / 256);
        set_device(device);
        repack_q8_0_shard_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), q, d8, n_rows_full, n_rows_shard, nb_full,
            nb_shard, experts, mode, row_start, block_off, row_map);
        check_launch(cudaGetLastError(), "repack_q8_0_shard_device", device);
    }

    void mamba_ssm_step_tp(const float *conv_out, const float *dt_raw,
                           const float *dt_bias, const float *ssm_a,
                           const float *ssm_d, float *state, float *yraw, int heads,
                           int groups, int inner, int conv_dim, int state_dim,
                           int head_dim, int device, cudaStream_t stream)
    {
        set_device(device);
        const size_t sh = static_cast<size_t>(state_dim / 16) * head_dim * sizeof(float);
        mamba_ssm_step_tp_kernel<<<heads, 512, sh, stream>>>(
            conv_out, dt_raw, dt_bias, ssm_a, ssm_d, state, yraw, heads, groups, inner,
            conv_dim, state_dim, head_dim);
        check_launch(cudaGetLastError(), "mamba_ssm_step_tp", device);
    }

    void mamba_scan_seq_tp_split(const float *conv_out, const float *dt_raw,
                                 int dt_stride, const float *dt_bias,
                                 const float *ssm_a, const float *ssm_d, float *state,
                                 float *partial, float *yraw, int T, int heads, int groups,
                                 int inner, int conv_dim, int state_dim, int head_dim,
                                 int device, cudaStream_t stream)
    {
        set_device(device);
        mamba_scan_seq_tp_split_kernel<<<heads * 2, 256, 0, stream>>>(
            conv_out, dt_raw, dt_stride, dt_bias, ssm_a, ssm_d, state, partial, T, heads,
            groups, inner, conv_dim, state_dim, head_dim);
        check_launch(cudaGetLastError(), "mamba_scan_seq_tp_split", device);
        const int64_t total = static_cast<int64_t>(T) * inner;
        mamba_scan_seq_tp_reduce_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                          stream>>>(
            conv_out, partial, ssm_d, yraw, total, heads, inner, conv_dim, head_dim);
        check_launch(cudaGetLastError(), "mamba_scan_seq_tp_reduce", device);
    }

    void attn_write_kv_half_tp(const float *kraw, const float *vraw, void *k_cache,
                               void *v_cache, const int32_t *pos_dev, int pos, int kv_dim,
                               int device, cudaStream_t stream)
    {
        set_device(device);
        attn_write_kv_half_tp_kernel<<<1, 256, 0, stream>>>(
            kraw, vraw, static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache),
            pos_dev, pos, kv_dim);
        check_launch(cudaGetLastError(), "attn_write_kv_half_tp", device);
    }

    void attn_write_kv_batch_half_tp(const float *kraw, const float *vraw, void *k_cache,
                                     void *v_cache, int pos0, int T, int kv_dim,
                                     int device, cudaStream_t stream)
    {
        const int64_t total = static_cast<int64_t>(T) * kv_dim;
        set_device(device);
        attn_write_kv_batch_half_tp_kernel<<<static_cast<unsigned>((total + 255) / 256),
                                             256, 0, stream>>>(
            kraw, vraw, static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache),
            pos0, T, kv_dim);
        check_launch(cudaGetLastError(), "attn_write_kv_batch_half_tp", device);
    }

    void tp_signal_flag(int32_t *flag, const int32_t *epoch_dev, int32_t epoch_scalar,
                        int device, cudaStream_t stream)
    {
        set_device(device);
        tp_signal_flag_kernel<<<1, 32, 0, stream>>>(flag, epoch_dev, epoch_scalar);
        check_launch(cudaGetLastError(), "tp_signal_flag", device);
    }

    void tp_wait_flag(const int32_t *peer_flag, const int32_t *epoch_dev,
                      int32_t epoch_scalar, int device, cudaStream_t stream)
    {
        set_device(device);
        tp_wait_flag_kernel<<<1, 32, 0, stream>>>(peer_flag, epoch_dev, epoch_scalar);
        check_launch(cudaGetLastError(), "tp_wait_flag", device);
    }

    void tp_allreduce_residual(float *h, const float *local_delta, const float *peer_delta,
                               int n, const int32_t *peer_flag, const int32_t *epoch_dev,
                               int32_t epoch_scalar, int device, cudaStream_t stream)
    {
        set_device(device);
        tp_allreduce_residual_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            h, local_delta, peer_delta, n, peer_flag, epoch_dev, epoch_scalar);
        check_launch(cudaGetLastError(), "tp_allreduce_residual", device);
    }

    void tp_add_batch(float *h, const float *local_delta, const float *peer_delta,
                      int64_t n, int device, cudaStream_t stream)
    {
        set_device(device);
        tp_add_batch_kernel<<<static_cast<unsigned>((n / 4 + 255) / 256), 256, 0, stream>>>(
            h, local_delta, peer_delta, n);
        check_launch(cudaGetLastError(), "tp_add_batch", device);
    }

    void tp_reduce_rmsnorm_q8_1(float *h, const float *local_delta,
                                 const float *peer_delta, const float *norm_w,
                                 float *xnorm, Q81 *out_q, int n, float eps,
                                 const float *extra_local, const float *extra_peer,
                                 const int32_t *peer_flag, const int32_t *epoch_dev,
                                 int32_t epoch_scalar, int device, cudaStream_t stream)
    {
        set_device(device);
        tp_reduce_rmsnorm_q8_1_kernel<<<1, 1024, 0, stream>>>(
            h, local_delta, peer_delta, norm_w, xnorm, out_q, n, eps, extra_local,
            extra_peer, peer_flag, epoch_dev, epoch_scalar);
        check_launch(cudaGetLastError(), "tp_reduce_rmsnorm_q8_1", device);
    }

    void argmax_f32_val(const float *x, int n, float *out_val, int32_t *out_idx,
                        int device, cudaStream_t stream)
    {
        set_device(device);
        argmax_f32_val_kernel<<<1, 256, 0, stream>>>(x, n, out_val, out_idx);
        check_launch(cudaGetLastError(), "argmax_f32_val", device);
    }
} // namespace lajilao::models::cascade3::kernels
