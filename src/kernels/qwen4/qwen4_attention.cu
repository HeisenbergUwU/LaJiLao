// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_qsa_device.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- QSA ----------------
        __global__ void qsa_q_prep_kernel(const float *__restrict__ qfull,
                                          const float *__restrict__ q_norm, int pos,
                                          float *__restrict__ q_out,
                                          float *__restrict__ gate_sig_out,
                                          const int32_t *pos_dev)
        {
            if (pos_dev != nullptr)
                pos = *pos_dev;
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float buf[256];
            __shared__ float red[8];
            const float qv = qfull[h * 512 + tid];
            float ss = warp_sum(qv * qv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                inv = rsqrtf(t / 256.0f + 1e-6f);
            }
            __syncthreads();
            buf[tid] = qv * inv * q_norm[tid];
            __syncthreads();
            if (tid < 32)
            {
                const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = buf[tid], b = buf[tid + 32];
                buf[tid] = a * cs - b * sn;
                buf[tid + 32] = a * sn + b * cs;
            }
            __syncthreads();
            q_out[h * 256 + tid] = buf[tid];
            const float g = qfull[h * 512 + 256 + tid];
            gate_sig_out[h * 256 + tid] = sigmoidf_dev(g);
        }

        __global__ void qsa_kv_prep_kernel(const float *__restrict__ k, const float *__restrict__ v,
                                           const float *__restrict__ k_norm, uint16_t *__restrict__ ck,
                                           uint16_t *__restrict__ cv, int pos, int context,
                                           const int32_t *pos_dev)
        {
            if (pos_dev != nullptr)
                pos = *pos_dev;
            const int kv = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            __shared__ float buf[256];
            __shared__ float red[8];
            const float kvv = k[kv * 256 + tid];
            float ss = warp_sum(kvv * kvv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float t = 0.0f;
                for (int i = 0; i < 8; ++i)
                    t += red[i];
                inv = rsqrtf(t / 256.0f + 1e-6f);
            }
            __syncthreads();
            buf[tid] = kvv * inv * k_norm[tid];
            __syncthreads();
            if (tid < 32)
            {
                const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = buf[tid], b = buf[tid + 32];
                buf[tid] = a * cs - b * sn;
                buf[tid + 32] = a * sn + b * cs;
            }
            __syncthreads();
            const size_t base = static_cast<size_t>(kv) * context * 256u +
                                static_cast<size_t>(pos) * 256u;
            const size_t off = base + static_cast<size_t>(tid & 31) * 8u +
                               static_cast<size_t>(tid >> 5);
            ck[off] = float_to_half_bits(buf[tid]);
            cv[off] = float_to_half_bits(v[kv * 256 + tid]);
        }

        // Short-context dense causal attention (pos < 2048) with sigmoid output gate + Q8_1.
        // One warp per query head (grid = heads, block = 32); each lane owns 8 dims
        // strided by 32 so each j is a contiguous 32-value output block.
        __global__ void qsa_attention_short_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv, int pos,
            int context, int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d,
            const int32_t *pos_dev)
        {
            if (pos_dev != nullptr)
                pos = *pos_dev;
            const int h = static_cast<int>(blockIdx.x);
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int kv = h / 8;
            const size_t kvbase = static_cast<size_t>(kv) * context * 256u;
            float qv[8];
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                qv[j] = q[h * 256 + d];
                acc[j] = 0.0f;
            }
            float m = -INFINITY;
            float l = 0.0f;
            for (int t = 0; t <= pos; ++t)
            {
                const size_t off = kvbase + static_cast<size_t>(t) * 256u +
                                   static_cast<size_t>(lane) * 8u;
                const uint4 kv = *reinterpret_cast<const uint4 *>(ck + off);
                const uint4 vv = *reinterpret_cast<const uint4 *>(cv + off);
                float prod = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    prod = fmaf(qv[j], half_word(kv, j), prod);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    prod += __shfl_xor_sync(0xffffffffu, prod, off);
                prod *= 0.0625f; // 1/sqrt(256)
                const float m_new = fmaxf(m, prod);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
                const float p = __expf(prod - m_new);
                l = l * alpha + p;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = fmaf(acc[j], alpha, p * half_word(vv, j));
                m = m_new;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                const float v = (acc[j] * inv_l) * gate_sig[h * 256 + d];
                write_split_block_from_warp(v, lane, out_q + h * 256 + j * 32, out_d + h * 8 + j);
            }
        }

        __global__ void qsa_attention_sparse_decode_split_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
            const int32_t *__restrict__ ids, int width, float *__restrict__ part,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d)
        {
            const int z = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int h = warp & 7;
            const int sub = warp >> 3;
            const int chunk = (width + kDecodeAttnSplit - 1) / kDecodeAttnSplit;
            const int begin = z * chunk;
            const int end = min(width, begin + chunk);
            const int mid = begin + ((end - begin) >> 1);
            const int s0 = (sub == 0) ? begin : mid;
            const int s1 = (sub == 0) ? mid : end;
            float qv[8], acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                qv[j] = q[h * 256 + d];
                acc[j] = 0.0f;
            }
            float m = -INFINITY;
            float l = 0.0f;
            for (int s = s0; s < s1; ++s)
            {
                const int cell = (ids == nullptr) ? s : ids[s];
                const size_t off = static_cast<size_t>(cell) * 256u +
                                   static_cast<size_t>(lane) * 8u;
                const uint4 kv = *reinterpret_cast<const uint4 *>(ck + off);
                const uint4 vv = *reinterpret_cast<const uint4 *>(cv + off);
                float prod = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    prod = fmaf(qv[j], half_word(kv, j), prod);
#pragma unroll
                for (int r = 16; r > 0; r >>= 1)
                    prod += __shfl_xor_sync(0xffffffffu, prod, r);
                prod *= 0.0625f;
                const float m_new = fmaxf(m, prod);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
                const float p = __expf(prod - m_new);
                l = l * alpha + p;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = fmaf(acc[j], alpha, p * half_word(vv, j));
                m = m_new;
            }
            __shared__ float s_acc[2][8][8][32];
            __shared__ float s_m[2][8];
            __shared__ float s_l[2][8];
            if (lane == 0)
            {
                s_m[sub][h] = m;
                s_l[sub][h] = l;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s_acc[sub][h][j][lane] = acc[j];
            __syncthreads();
            if (sub == 0)
            {
                const float m0 = s_m[0][h], l0 = s_l[0][h];
                const float m1 = s_m[1][h], l1 = s_l[1][h];
                float M, L;
                float w0 = 0.0f, w1 = 0.0f;
                if (l0 <= 0.0f)
                {
                    M = m1;
                    L = l1;
                    w1 = 1.0f;
                }
                else if (l1 <= 0.0f)
                {
                    M = m0;
                    L = l0;
                    w0 = 1.0f;
                }
                else
                {
                    M = fmaxf(m0, m1);
                    w0 = __expf(m0 - M);
                    w1 = __expf(m1 - M);
                    L = w0 * l0 + w1 * l1;
                }
                float *pb = part + static_cast<size_t>(z * 8 + h) * 258u;
                if (lane == 0)
                {
                    pb[0] = M;
                    pb[1] = L;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    pb[2 + j * 32 + lane] =
                        w0 * s_acc[0][h][j][lane] + w1 * s_acc[1][h][j][lane];
            }
            (void)gate_sig;
            (void)out_q;
            (void)out_d;
        }

        __global__ void qsa_attention_sparse_decode_merge_kernel(
            const float *__restrict__ part, const float *__restrict__ gate_sig,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float M = -INFINITY;
            float L = 0.0f;
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = 0.0f;
            for (int z = warp; z < kDecodeAttnSplit; z += 16)
            {
                const float *pb = part + static_cast<size_t>(z * 8 + h) * 258u;
                if (pb[1] <= 0.0f)
                    continue;
                const float mz = pb[0];
                if (mz > M)
                {
                    const float sc = (M == -INFINITY) ? 0.0f : __expf(M - mz);
                    L *= sc;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[j] *= sc;
                    M = mz;
                }
                const float w = __expf(mz - M);
                L += w * pb[1];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] += w * pb[2 + j * 32 + lane];
            }
            __shared__ float s_acc[16][8][32];
            __shared__ float s_m[16];
            __shared__ float s_l[16];
            if (lane == 0)
            {
                s_m[warp] = M;
                s_l[warp] = L;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s_acc[warp][j][lane] = acc[j];
            __syncthreads();
            if (warp == 0)
            {
                float GM = -INFINITY;
#pragma unroll
                for (int w = 0; w < 16; ++w)
                    if (s_l[w] > 0.0f && s_m[w] > GM)
                        GM = s_m[w];
                float GL = 0.0f;
                float gacc[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gacc[j] = 0.0f;
#pragma unroll
                for (int w = 0; w < 16; ++w)
                {
                    if (s_l[w] <= 0.0f)
                        continue;
                    const float ww = __expf(s_m[w] - GM);
                    GL += ww * s_l[w];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        gacc[j] += ww * s_acc[w][j][lane];
                }
                const float inv = 1.0f / GL;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int d = j * 32 + lane;
                    const float v = (gacc[j] * inv) * gate_sig[h * 256 + d];
                    write_split_block_from_warp(v, lane, out_q + h * 256 + j * 32,
                                                out_d + h * 8 + j);
                }
            }
        }

        __global__ void qsa_attention_sparse_decode_merge1_kernel(
            const float *__restrict__ part, float *__restrict__ partials)
        {
            const int block = static_cast<int>(blockIdx.x);
            const int h = block >> 2;
            const int chunk = block & 3;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int zbase = chunk * 32;
            float M = -INFINITY;
            float L = 0.0f;
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = 0.0f;
            for (int z = zbase + warp; z < zbase + 32; z += 8)
            {
                const float *pb = part + static_cast<size_t>(z * 8 + h) * 258u;
                if (pb[1] <= 0.0f)
                    continue;
                const float mz = pb[0];
                if (mz > M)
                {
                    const float sc = (M == -INFINITY) ? 0.0f : __expf(M - mz);
                    L *= sc;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[j] *= sc;
                    M = mz;
                }
                const float w = __expf(mz - M);
                L += w * pb[1];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] += w * pb[2 + j * 32 + lane];
            }
            __shared__ float s_acc[8][8][32];
            __shared__ float s_m[8];
            __shared__ float s_l[8];
            if (lane == 0)
            {
                s_m[warp] = M;
                s_l[warp] = L;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s_acc[warp][j][lane] = acc[j];
            __syncthreads();
            if (warp == 0)
            {
                float GM = -INFINITY;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    if (s_l[w] > 0.0f && s_m[w] > GM)
                        GM = s_m[w];
                float GL = 0.0f;
                float gacc[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gacc[j] = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                {
                    if (s_l[w] <= 0.0f)
                        continue;
                    const float ww = __expf(s_m[w] - GM);
                    GL += ww * s_l[w];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        gacc[j] += ww * s_acc[w][j][lane];
                }
                float *pb = partials + static_cast<size_t>(block) * 258u;
                if (lane == 0)
                {
                    pb[0] = GM;
                    pb[1] = GL;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    pb[2 + j * 32 + lane] = gacc[j];
            }
        }

        __global__ void qsa_attention_sparse_decode_merge2_kernel(
            const float *__restrict__ partials, const float *__restrict__ gate_sig,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float M = -INFINITY;
            float L = 0.0f;
            float acc = 0.0f;
            for (int p = 0; p < 4; ++p)
            {
                const float *pb = partials + static_cast<size_t>(h * 4 + p) * 258u;
                if (pb[1] <= 0.0f)
                    continue;
                const float mp = pb[0];
                if (mp > M)
                {
                    const float sc = (M == -INFINITY) ? 0.0f : __expf(M - mp);
                    L *= sc;
                    acc *= sc;
                    M = mp;
                }
                const float w = __expf(mp - M);
                L += w * pb[1];
                acc += w * pb[2 + warp * 32 + lane];
            }
            const int d = warp * 32 + lane;
            const float v = (acc / L) * gate_sig[h * 256 + d];
            write_split_block_from_warp(v, lane, out_q + h * 256 + warp * 32,
                                        out_d + h * 8 + warp);
        }

        __global__ void qsa_attention_dense_multihead_batch_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv, int base_pos,
            int context, int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d, int T)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int width = base_pos + t + 1;
            const float *qt = q + static_cast<size_t>(t) * 2048u;
            const float *gt = gate_sig + static_cast<size_t>(t) * 2048u;
            float q0[8], q1[8], a0[8], a1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                q0[j] = qt[(warp * 2) * 256 + d];
                q1[j] = qt[(warp * 2 + 1) * 256 + d];
                a0[j] = 0.0f;
                a1[j] = 0.0f;
            }
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;
            for (int s = 0; s < width; ++s)
            {
                const size_t off = static_cast<size_t>(s) * 256u +
                                   static_cast<size_t>(lane) * 8u;
                const uint4 kvv = *reinterpret_cast<const uint4 *>(ck + off);
                const uint4 vvv = *reinterpret_cast<const uint4 *>(cv + off);
                float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const float kv = half_word(kvv, j);
                    p0 = fmaf(q0[j], kv, p0);
                    p1 = fmaf(q1[j], kv, p1);
                }
#pragma unroll
                for (int r = 16; r > 0; r >>= 1)
                {
                    p0 += __shfl_xor_sync(0xffffffffu, p0, r);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, r);
                }
                p0 *= 0.0625f;
                p1 *= 0.0625f;
                float al0 = 1.0f, e0;
                if (p0 > m0)
                {
                    al0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - p0);
                    e0 = 1.0f;
                    m0 = p0;
                }
                else
                {
                    e0 = __expf(p0 - m0);
                }
                l0 = l0 * al0 + e0;
                float al1 = 1.0f, e1;
                if (p1 > m1)
                {
                    al1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - p1);
                    e1 = 1.0f;
                    m1 = p1;
                }
                else
                {
                    e1 = __expf(p1 - m1);
                }
                l1 = l1 * al1 + e1;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const float vv = half_word(vvv, j);
                    a0[j] = fmaf(a0[j], al0, e0 * vv);
                    a1[j] = fmaf(a1[j], al1, e1 * vv);
                }
            }
            const float inv0 = 1.0f / l0;
            const float inv1 = 1.0f / l1;
            int8_t *oq = out_q + static_cast<size_t>(t) * 2048u;
            uint16_t *od = out_d + static_cast<size_t>(t) * 64u;
            const int h0 = warp * 2, h1 = warp * 2 + 1;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                const float v0 = (a0[j] * inv0) * gt[h0 * 256 + d];
                const float v1 = (a1[j] * inv1) * gt[h1 * 256 + d];
                write_split_block_from_warp(v0, lane, oq + h0 * 256 + j * 32,
                                            od + h0 * 8 + j);
                write_split_block_from_warp(v1, lane, oq + h1 * 256 + j * 32,
                                            od + h1 * 8 + j);
            }
            (void)context;
        }

        __global__ void qsa_attention_sparse_batch_split_kernel(
            const float *__restrict__ q, const uint16_t *__restrict__ ck,
            const uint16_t *__restrict__ cv, const int32_t *__restrict__ ids, int base_pos,
            int cap, float *__restrict__ part, int T)
        {
            const int z = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int h = tid >> 5;
            const int n_kv = base_pos + t + 1;
            const int width = n_kv < kQsaSelectionWidth ? n_kv : kQsaSelectionWidth;
            const int chunk = (width + kDecodeAttnSplitBatch - 1) / kDecodeAttnSplitBatch;
            const int begin = z * chunk;
            const int end = min(width, begin + chunk);
            const int32_t *idrow = ids + static_cast<size_t>(t) * cap;
            const float *qt = q + static_cast<size_t>(t) * 2048u;
            float qv[8], acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                qv[j] = qt[h * 256 + d];
                acc[j] = 0.0f;
            }
            float m = -INFINITY;
            float l = 0.0f;
            for (int s = begin; s < end; ++s)
            {
                const int cell = idrow[s];
                const size_t off = static_cast<size_t>(cell) * 256u +
                                   static_cast<size_t>(lane) * 8u;
                const uint4 kv = *reinterpret_cast<const uint4 *>(ck + off);
                const uint4 vv = *reinterpret_cast<const uint4 *>(cv + off);
                float prod = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    prod = fmaf(qv[j], half_word(kv, j), prod);
#pragma unroll
                for (int r = 16; r > 0; r >>= 1)
                    prod += __shfl_xor_sync(0xffffffffu, prod, r);
                prod *= 0.0625f;
                const float m_new = fmaxf(m, prod);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
                const float p = __expf(prod - m_new);
                l = l * alpha + p;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = fmaf(acc[j], alpha, p * half_word(vv, j));
                m = m_new;
            }
            float *pb = part + static_cast<size_t>((t * kDecodeAttnSplitBatch + z) * 8 + h) * 258u;
            if (lane == 0)
            {
                pb[0] = m;
                pb[1] = l;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                pb[2 + j * 32 + lane] = acc[j];
        }

        __global__ void qsa_attention_sparse_batch_merge_kernel(
            const float *__restrict__ part, const float *__restrict__ gate_sig, int T,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d)
        {
            const int t = static_cast<int>(blockIdx.x);
            const int h = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int lane = static_cast<int>(threadIdx.x);
            float M = -INFINITY;
            for (int z = 0; z < kDecodeAttnSplitBatch; ++z)
            {
                const float *pb = part + static_cast<size_t>((t * kDecodeAttnSplitBatch + z) * 8 + h) * 258u;
                if (pb[1] > 0.0f && pb[0] > M)
                    M = pb[0];
            }
            float lsum = 0.0f;
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = 0.0f;
            for (int z = 0; z < kDecodeAttnSplitBatch; ++z)
            {
                const float *pb = part + static_cast<size_t>((t * kDecodeAttnSplitBatch + z) * 8 + h) * 258u;
                if (pb[1] <= 0.0f)
                    continue;
                const float w = __expf(pb[0] - M);
                lsum += w * pb[1];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] += w * pb[2 + j * 32 + lane];
            }
            const float inv = 1.0f / lsum;
            const float *gt = gate_sig + static_cast<size_t>(t) * 2048u + h * 256;
            int8_t *oq = out_q + static_cast<size_t>(t) * 2048u;
            uint16_t *od = out_d + static_cast<size_t>(t) * 64u;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                const float v = (acc[j] * inv) * gt[d];
                write_split_block_from_warp(v, lane, oq + h * 256 + j * 32, od + h * 8 + j);
            }
        }

        // Tensor-core sparse attention for prefill batches (one CTA per token).
        // QK and PV use mma.sync.m16n8k8 (sm_75) with online softmax; K/V are
        // staged once per 32-cell tile in shared memory instead of being re-read
        // by every head warp.
        __global__ void __launch_bounds__(128) qsa_attention_sparse_tc_batch_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
            const int32_t *__restrict__ ids, int base_pos, int cap,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d, int T)
        {
            constexpr int BN = 32;
            constexpr int KSTRIDE = 264;
            constexpr int VSTRIDE = BN + 2;
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int n_kv = base_pos + t + 1;
            const int width = n_kv < kQsaSelectionWidth ? n_kv : kQsaSelectionWidth;
            const int32_t *idrow = ids + static_cast<size_t>(t) * cap;
            const float *qt = q + static_cast<size_t>(t) * 2048u;
            uint32_t qa[32];
#pragma unroll
            for (int ks = 0; ks < 32; ++ks)
            {
                const int d0 = (2 * tig) * 32 + ks;
                const int d1 = (2 * tig + 1) * 32 + ks;
                const __half2 hv = __floats2half2_rn(qt[g * 256 + d0], qt[g * 256 + d1]);
                qa[ks] = *reinterpret_cast<const uint32_t *>(&hv);
            }
            __shared__ __align__(16) union SharedKV
            {
                __half k[BN][KSTRIDE];
                __half v[256][VSTRIDE];
                float o[8][256];
            } sm;
            __shared__ __align__(16) __half sP[8][BN];
            __shared__ float sS[8][BN];
            __shared__ float sM[8];
            __shared__ float sL[8];
            __shared__ float sAlpha[8];
            float o_acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                o_acc[nt][0] = 0.0f;
                o_acc[nt][1] = 0.0f;
                o_acc[nt][2] = 0.0f;
                o_acc[nt][3] = 0.0f;
            }
            const int ntiles = (width + BN - 1) / BN;
            for (int tile = 0; tile < ntiles; ++tile)
            {
                const int base_cell = tile * BN;
                if (tile > 0)
                    __syncthreads();
                for (int idx = tid; idx < BN * 32; idx += 128)
                {
                    const int c = idx >> 5;
                    const int seg = idx & 31;
                    const int s = base_cell + c;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (s < width)
                    {
                        const int cell = idrow[s];
                        val = *reinterpret_cast<const uint4 *>(
                            ck + static_cast<size_t>(cell) * 256u + static_cast<size_t>(seg) * 8u);
                    }
                    *reinterpret_cast<uint4 *>(&sm.k[c][seg * 8]) = val;
                }
                __syncthreads();
                float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int kcell = warp * 8 + g;
#pragma unroll
                for (int ks = 0; ks < 32; ks += 2)
                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][ks * 8 + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][(ks + 1) * 8 + 2 * tig]);
                    mma_f16_m16n8k8(sa, qa[ks], 0u, b0);
                    mma_f16_m16n8k8(sb, qa[ks + 1], 0u, b1);
                }
                const int c0 = warp * 8 + 2 * tig;
                const float sc0 = (sa[0] + sb[0]) * 0.0625f;
                const float sc1 = (sa[1] + sb[1]) * 0.0625f;
                sS[g][c0] = (base_cell + c0 < width) ? sc0 : -INFINITY;
                sS[g][c0 + 1] = (base_cell + c0 + 1 < width) ? sc1 : -INFINITY;
                __syncthreads();
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int h = warp * 2 + r;
                    const float sc = sS[h][lane];
                    float mx = sc;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                    const float Mold = (tile == 0) ? -INFINITY : sM[h];
                    const float Lold = (tile == 0) ? 0.0f : sL[h];
                    const float Mnew = fmaxf(Mold, mx);
                    const float alpha = (Mold == -INFINITY) ? 0.0f : __expf(Mold - Mnew);
                    const float p = (sc == -INFINITY) ? 0.0f : __expf(sc - Mnew);
                    float psum = p;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        psum += __shfl_xor_sync(0xffffffffu, psum, off);
                    if (lane == 0)
                    {
                        sM[h] = Mnew;
                        sL[h] = Lold * alpha + psum;
                        sAlpha[h] = alpha;
                    }
                    sP[h][lane] = __float2half_rn(p);
                }
                for (int idx = tid; idx < BN * 32; idx += 128)
                {
                    const int c = idx >> 5;
                    const int seg = idx & 31;
                    const int s = base_cell + c;
                    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                    if (s < width)
                    {
                        const int cell = idrow[s];
                        raw = *reinterpret_cast<const uint4 *>(
                            cv + static_cast<size_t>(cell) * 256u + static_cast<size_t>(seg) * 8u);
                    }
                    const uint16_t *w = reinterpret_cast<const uint16_t *>(&raw);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        sm.v[j * 32 + seg][c] = __ushort_as_half(w[j]);
                }
                __syncthreads();
                const float alpha = sAlpha[g];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    o_acc[nt][0] *= alpha;
                    o_acc[nt][1] *= alpha;
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    const int dim0 = warp * 64 + nt * 8;
#pragma unroll
                    for (int ck0 = 0; ck0 < BN; ck0 += 8)
                    {
                        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(
                            &sP[g][ck0 + 2 * tig]);
                        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                            &sm.v[dim0 + g][ck0 + 2 * tig]);
                        mma_f16_m16n8k8(o_acc[nt], a0, 0u, b0);
                    }
                }
            }
            __syncthreads();
            const float inv_l = 1.0f / sL[g];
            float *sO = &sm.o[0][0];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                const int dim0 = warp * 64 + nt * 8;
                const int d = dim0 + 2 * tig;
                sO[g * 256 + d] = o_acc[nt][0] * inv_l;
                sO[g * 256 + d + 1] = o_acc[nt][1] * inv_l;
            }
            __syncthreads();
            const float *gt = gate_sig + static_cast<size_t>(t) * 2048u;
            int8_t *oq = out_q + static_cast<size_t>(t) * 2048u;
            uint16_t *od = out_d + static_cast<size_t>(t) * 64u;
            for (int blk = warp; blk < 64; blk += 4)
            {
                const int h = blk >> 3;
                const int b = blk & 7;
                const int d = b * 32 + lane;
                const float v = sO[h * 256 + d] * gt[h * 256 + d];
                write_split_block_from_warp(v, lane, oq + h * 256 + b * 32, od + h * 8 + b);
            }
        }

        __global__ void qsa_q_prep_batch_kernel(const float *__restrict__ qfull,
                                                const float *__restrict__ q_norm, int base_pos,
                                                float *__restrict__ q_out,
                                                float *__restrict__ gate_sig_out)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int pos = base_pos + t;
            const float *qf = qfull + static_cast<size_t>(t) * 4608u;
            float *qo = q_out + static_cast<size_t>(t) * 2048u;
            float *gs = gate_sig_out + static_cast<size_t>(t) * 2048u;
            __shared__ float buf[256];
            __shared__ float red[8];
            const float qv = qf[h * 512 + tid];
            float ss = warp_sum(qv * qv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float tsum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    tsum += red[i];
                inv = rsqrtf(tsum / 256.0f + 1e-6f);
            }
            __syncthreads();
            buf[tid] = qv * inv * q_norm[tid];
            __syncthreads();
            if (tid < 32)
            {
                const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = buf[tid], b = buf[tid + 32];
                buf[tid] = a * cs - b * sn;
                buf[tid + 32] = a * sn + b * cs;
            }
            __syncthreads();
            qo[h * 256 + tid] = buf[tid];
            gs[h * 256 + tid] = sigmoidf_dev(qf[h * 512 + 256 + tid]);
        }

        __global__ void qsa_kv_prep_batch_kernel(const float *__restrict__ qfull,
                                                 const float *__restrict__ k_norm,
                                                 uint16_t *__restrict__ ck,
                                                 uint16_t *__restrict__ cv, int base_pos,
                                                 int context)
        {
            const int t = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int pos = base_pos + t;
            const float *qf = qfull + static_cast<size_t>(t) * 4608u;
            const float *k = qf + 4096;
            const float *v = qf + 4352;
            __shared__ float buf[256];
            __shared__ float red[8];
            const float kvv = k[tid];
            float ss = warp_sum(kvv * kvv);
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float sum = 0.0f;
                for (int i = 0; i < 8; ++i)
                    sum += red[i];
                inv = rsqrtf(sum / 256.0f + 1e-6f);
            }
            __syncthreads();
            buf[tid] = kvv * inv * k_norm[tid];
            __syncthreads();
            if (tid < 32)
            {
                const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = buf[tid], b = buf[tid + 32];
                buf[tid] = a * cs - b * sn;
                buf[tid + 32] = a * sn + b * cs;
            }
            __syncthreads();
            const size_t off = static_cast<size_t>(pos) * 256u +
                               static_cast<size_t>(tid & 31) * 8u +
                               static_cast<size_t>(tid >> 5);
            ck[off] = float_to_half_bits(buf[tid]);
            cv[off] = float_to_half_bits(v[tid]);
            (void)context;
        }

        __global__ void qsa_attention_batch_kernel(const float *__restrict__ q,
                                                   const float *__restrict__ gate_sig,
                                                   const uint16_t *__restrict__ ck,
                                                   const uint16_t *__restrict__ cv, int base_pos,
                                                   int context, int8_t *__restrict__ out_q,
                                                   uint16_t *__restrict__ out_d)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int qpos = base_pos + t;
            const float *qt = q + static_cast<size_t>(t) * 2048u;
            const float *gt = gate_sig + static_cast<size_t>(t) * 2048u;
            int8_t *oq = out_q + static_cast<size_t>(t) * 2048u;
            uint16_t *od = out_d + static_cast<size_t>(t) * 64u;
            float qv[8];
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                qv[j] = qt[h * 256 + d];
                acc[j] = 0.0f;
            }
            float m = -INFINITY;
            float l = 0.0f;
            for (int s = 0; s <= qpos; ++s)
            {
                const size_t off = static_cast<size_t>(s) * 256u +
                                   static_cast<size_t>(lane) * 8u;
                const uint4 kv = *reinterpret_cast<const uint4 *>(ck + off);
                const uint4 vv = *reinterpret_cast<const uint4 *>(cv + off);
                float prod = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    prod = fmaf(qv[j], half_word(kv, j), prod);
#pragma unroll
                for (int r = 16; r > 0; r >>= 1)
                    prod += __shfl_xor_sync(0xffffffffu, prod, r);
                prod *= 0.0625f;
                const float m_new = fmaxf(m, prod);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
                const float p = __expf(prod - m_new);
                l = l * alpha + p;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = fmaf(acc[j], alpha, p * half_word(vv, j));
                m = m_new;
            }
            const float inv_l = 1.0f / l;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = j * 32 + lane;
                const float v = (acc[j] * inv_l) * gt[h * 256 + d];
                write_split_block_from_warp(v, lane, oq + h * 256 + j * 32, od + h * 8 + j);
            }
            (void)context;
        }

    } // namespace

    void qsa_q_prep(const float *qfull, const float *q_norm, int pos, float *q_out,
                    float *gate_sig_out, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_q_prep");
        qsa_q_prep_kernel<<<16, 256, 0, stream>>>(qfull, q_norm, pos, q_out, gate_sig_out,
                                                  nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_q_prep launch", device);
    }

    void qsa_q_prep_tp(const float *qfull, const float *q_norm, int pos, float *q_out,
                       float *gate_sig_out, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_q_prep_tp");
        qsa_q_prep_kernel<<<8, 256, 0, stream>>>(qfull, q_norm, pos, q_out, gate_sig_out,
                                                 nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_q_prep_tp launch", device);
    }

    void qsa_q_prep_tp_dyn(const float *qfull, const float *q_norm, const int32_t *pos_dev,
                           float *q_out, float *gate_sig_out, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_q_prep_tp_dyn");
        qsa_q_prep_kernel<<<8, 256, 0, stream>>>(qfull, q_norm, 0, q_out, gate_sig_out, pos_dev);
        QWEN4_CHECK(cudaGetLastError(), "qsa_q_prep_tp_dyn launch", device);
    }

    void qsa_kv_prep(const float *k, const float *v, const float *k_norm, void *cache_k_half,
                     void *cache_v_half, int pos, int context, int device,
                     cudaStream_t stream)
    {
        if (pos < 0 || pos >= context)
            throw std::invalid_argument("qsa_kv_prep: position out of context");
        DeviceGuard guard(device, "qsa_kv_prep");
        qsa_kv_prep_kernel<<<2, 256, 0, stream>>>(
            k, v, k_norm, static_cast<uint16_t *>(cache_k_half),
            static_cast<uint16_t *>(cache_v_half), pos, context, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_kv_prep launch", device);
    }

    void qsa_kv_prep_tp(const float *k, const float *v, const float *k_norm, void *cache_k_half,
                        void *cache_v_half, int pos, int context, int device,
                        cudaStream_t stream)
    {
        if (pos < 0 || pos >= context)
            throw std::invalid_argument("qsa_kv_prep_tp: position out of context");
        DeviceGuard guard(device, "qsa_kv_prep_tp");
        qsa_kv_prep_kernel<<<1, 256, 0, stream>>>(
            k, v, k_norm, static_cast<uint16_t *>(cache_k_half),
            static_cast<uint16_t *>(cache_v_half), pos, context, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_kv_prep_tp launch", device);
    }

    void qsa_kv_prep_tp_dyn(const float *k, const float *v, const float *k_norm,
                            void *cache_k_half, void *cache_v_half, const int32_t *pos_dev,
                            int context, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_kv_prep_tp_dyn");
        qsa_kv_prep_kernel<<<1, 256, 0, stream>>>(
            k, v, k_norm, static_cast<uint16_t *>(cache_k_half),
            static_cast<uint16_t *>(cache_v_half), 0, context, pos_dev);
        QWEN4_CHECK(cudaGetLastError(), "qsa_kv_prep_tp_dyn launch", device);
    }

    void qsa_attention_short(const float *q, const float *gate_sig, const void *cache_k_half,
                             const void *cache_v_half, int pos, int context, int8_t *out_q,
                             uint16_t *out_d, int device, cudaStream_t stream)
    {
        if (pos < 0 || pos >= context)
            throw std::invalid_argument("qsa_attention_short: position out of context");
        DeviceGuard guard(device, "qsa_attention_short");
        qsa_attention_short_kernel<<<16, 32, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), pos, context, out_q, out_d, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_short launch", device);
    }

    void qsa_attention_tp(const float *q, const float *gate_sig, const void *cache_k_half,
                          const void *cache_v_half, int pos, int context, int8_t *out_q,
                          uint16_t *out_d, int device, cudaStream_t stream)
    {
        if (pos < 0 || pos >= context)
            throw std::invalid_argument("qsa_attention_tp: position out of context");
        DeviceGuard guard(device, "qsa_attention_tp");
        qsa_attention_short_kernel<<<8, 32, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), pos, context, out_q, out_d, nullptr);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_tp launch", device);
    }

    void qsa_attention_tp_dyn(const float *q, const float *gate_sig, const void *cache_k_half,
                              const void *cache_v_half, const int32_t *pos_dev, int context,
                              int8_t *out_q, uint16_t *out_d, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_attention_tp_dyn");
        qsa_attention_short_kernel<<<8, 32, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), 0, context, out_q, out_d, pos_dev);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_tp_dyn launch", device);
    }

    void qsa_q_prep_batch(const float *qfull, const float *q_norm, int base_pos, float *q_out,
                          float *gate_sig_out, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_q_prep_batch");
        qsa_q_prep_batch_kernel<<<dim3(8, T), 256, 0, stream>>>(qfull, q_norm, base_pos, q_out,
                                                                 gate_sig_out);
        QWEN4_CHECK(cudaGetLastError(), "qsa_q_prep_batch launch", device);
    }

    void qsa_kv_prep_batch(const float *qfull, const float *k_norm, void *cache_k_half,
                           void *cache_v_half, int base_pos, int context, int T, int device,
                           cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_kv_prep_batch");
        qsa_kv_prep_batch_kernel<<<T, 256, 0, stream>>>(
            qfull, k_norm, static_cast<uint16_t *>(cache_k_half),
            static_cast<uint16_t *>(cache_v_half), base_pos, context);
        QWEN4_CHECK(cudaGetLastError(), "qsa_kv_prep_batch launch", device);
    }

    void qsa_attention_batch(const float *q, const float *gate_sig, const void *cache_k_half,
                             const void *cache_v_half, int base_pos, int context, int8_t *out_q,
                             uint16_t *out_d, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_attention_batch");
        qsa_attention_batch_kernel<<<dim3(8, T), 32, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), base_pos, context, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_batch launch", device);
    }

    void qsa_attention_sparse_decode(const float *q, const float *gate_sig,
                                     const void *cache_k_half, const void *cache_v_half,
                                     const int32_t *ids, int width, float *part, int8_t *out_q,
                                     uint16_t *out_d, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_attention_sparse_decode");
        qsa_attention_sparse_decode_split_kernel<<<kDecodeAttnSplit, 512, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), ids, width, part, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_sparse_decode split launch", device);
        float *partials = part + static_cast<size_t>(kDecodeAttnSplit) * 8u * 258u;
        qsa_attention_sparse_decode_merge1_kernel<<<32, 256, 0, stream>>>(part, partials);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_sparse_decode merge1 launch", device);
        qsa_attention_sparse_decode_merge2_kernel<<<8, 256, 0, stream>>>(partials, gate_sig,
                                                                         out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_sparse_decode merge2 launch", device);
    }

    void qsa_attention_dense_multihead_batch(const float *q, const float *gate_sig,
                                             const void *cache_k_half, const void *cache_v_half,
                                             int base_pos, int context, int8_t *out_q,
                                             uint16_t *out_d, int T, int device,
                                             cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_attention_dense_multihead_batch");
        qsa_attention_dense_multihead_batch_kernel<<<T, 128, 0, stream>>>(
            q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
            static_cast<const uint16_t *>(cache_v_half), base_pos, context, out_q, out_d, T);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_dense_multihead_batch launch", device);
    }

    void qsa_attention_sparse_batch(const float *q, const float *gate_sig,
                                    const void *cache_k_half, const void *cache_v_half,
                                    const int32_t *ids, int base_pos, int cap, int T,
                                    int8_t *out_q, uint16_t *out_d, float *scratch, int device,
                                    cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_attention_sparse_batch");
        const uint16_t *ck = static_cast<const uint16_t *>(cache_k_half);
        const uint16_t *cv = static_cast<const uint16_t *>(cache_v_half);
        if (T <= 16 && scratch != nullptr)
        {
            const dim3 sg(static_cast<unsigned>(kDecodeAttnSplitBatch), static_cast<unsigned>(T));
            qsa_attention_sparse_batch_split_kernel<<<sg, 256, 0, stream>>>(
                q, ck, cv, ids, base_pos, cap, scratch, T);
            const dim3 mg(static_cast<unsigned>(T), 8);
            qsa_attention_sparse_batch_merge_kernel<<<mg, 32, 0, stream>>>(
                scratch, gate_sig, T, out_q, out_d);
        }
        else
            qsa_attention_sparse_tc_batch_kernel<<<T, 128, 0, stream>>>(
                q, gate_sig, ck, cv, ids, base_pos, cap, out_q, out_d, T);
        QWEN4_CHECK(cudaGetLastError(), "qsa_attention_sparse_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
