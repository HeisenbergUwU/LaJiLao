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
            qsa_norm_rope_256(qfull + h * 512, q_norm, pos, buf, red, tid, lane, warp);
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
            qsa_norm_rope_256(k + kv * 256, k_norm, pos, buf, red, tid, lane, warp);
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
                qsa_attn8_step(qv, ck, cv, off, m, l, acc);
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
                qsa_attn8_step(qv, ck, cv, off, m, l, acc);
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
            qsa_merge_partial_range(part, h, warp, kDecodeAttnSplit, 16, lane, M, L, acc);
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
                float GM, GL, gacc[8];
                qsa_merge_warp_partials<16>(s_acc, s_m, s_l, lane, GM, GL, gacc);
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
            qsa_merge_partial_range(part, h, zbase + warp, zbase + 32, 8, lane, M, L, acc);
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
                float GM, GL, gacc[8];
                qsa_merge_warp_partials<8>(s_acc, s_m, s_l, lane, GM, GL, gacc);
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
                qsa_attn8_step(qv, ck, cv, off, m, l, acc);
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

        __device__ __forceinline__ void mma_f16_m16n8k8_acc2(
            float &d0, float &d1, uint32_t a0, uint32_t a1, uint32_t b0)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            float t0, t1;
            const float z0 = 0.0f;
            const float z1 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%7,%8};\n"
                : "+f"(d0), "+f"(d1), "=f"(t0), "=f"(t1)
                : "r"(a0), "r"(a1), "r"(b0), "f"(z0), "f"(z1));
#endif
        }

        // Tensor-core sparse attention for prefill batches (one CTA per token).
        // QK and PV use mma.sync.m16n8k8 (sm_75) with online softmax; K/V are
        // staged once per 32-cell tile in shared memory instead of being re-read
        // by every head warp.
        __global__ void __launch_bounds__(128, 3) qsa_attention_sparse_tc_batch_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
            const int32_t *__restrict__ ids, int base_pos, int cap,
            int8_t *__restrict__ out_q, uint16_t *__restrict__ out_d, int T)
        {
            constexpr int BN = 32;
            constexpr int KSTRIDE = 264;
            constexpr int VSTRIDE = BN;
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
            const int32_t *idrow = (ids == nullptr)
                                       ? nullptr
                                       : ids + static_cast<size_t>(t) * cap;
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
            __shared__ int32_t s_ids[BN];
            __shared__ float sM[8];
            __shared__ float sL[8];
            __shared__ float sAlpha[8];
            float o_acc[8][2];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                o_acc[nt][0] = 0.0f;
                o_acc[nt][1] = 0.0f;
            }
            const uint32_t *vwords = reinterpret_cast<const uint32_t *>(sm.v);
            const int base_vw = warp * 1024 + g * 16;
            const int ntiles = (width + BN - 1) / BN;
            if (tid < BN)
                s_ids[tid] = (tid < width)
                                 ? ((idrow == nullptr) ? tid : idrow[tid])
                                 : 0;
            __syncthreads();
            uint4 kpre[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int s = warp * 8 + j;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (s < width)
                {
                    const int cell = (idrow == nullptr) ? s : idrow[s];
                    val = *reinterpret_cast<const uint4 *>(
                        ck + static_cast<size_t>(cell) * 256u + static_cast<size_t>(lane) * 8u);
                }
                kpre[j] = val;
            }
            for (int tile = 0; tile < ntiles; ++tile)
            {
                const int base_cell = tile * BN;
                if (tile > 0)
                    __syncthreads();
                int ids8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int s = base_cell + warp * 8 + j;
                    ids8[j] = (s < width) ? s_ids[warp * 8 + j] : 0;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int c = warp * 8 + j;
                    *reinterpret_cast<uint4 *>(&sm.k[c][lane * 8]) = kpre[j];
                }
                __syncwarp();
                float sa0 = 0.0f, sa1 = 0.0f, sb0 = 0.0f, sb1 = 0.0f;
                const int kcell = warp * 8 + g;
#pragma unroll
                for (int ks = 0; ks < 32; ks += 2)
                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][ks * 8 + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][(ks + 1) * 8 + 2 * tig]);
                    mma_f16_m16n8k8_acc2(sa0, sa1, qa[ks], 0u, b0);
                    mma_f16_m16n8k8_acc2(sb0, sb1, qa[ks + 1], 0u, b1);
                }
                const int c0 = warp * 8 + 2 * tig;
                const float sc0 = (sa0 + sb0) * 0.0625f;
                const float sc1 = (sa1 + sb1) * 0.0625f;
                const int sfg = (g & 1) | (((g >> 1) & 3) << 3);
                const int swc = c0 ^ sfg;
                sS[g][swc] = (base_cell + c0 < width) ? sc0 : -INFINITY;
                sS[g][swc ^ 1] = (base_cell + c0 + 1 < width) ? sc1 : -INFINITY;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int c = warp * 8 + j;
                    const int s = base_cell + c;
                    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                    if (s < width)
                        raw = *reinterpret_cast<const uint4 *>(
                            cv + static_cast<size_t>(ids8[j]) * 256u +
                            static_cast<size_t>(lane) * 8u);
                    kpre[j] = raw;
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const int h = warp * 2 + r;
                    const int sfh = (h & 1) | (((h >> 1) & 3) << 3);
                    const float sc = sS[h][lane ^ sfh];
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
                    {
                        const int swp = (lane >> 1) ^ (((h >> 1) & 3) << 2);
                        reinterpret_cast<__half *>(sP)[h * BN + swp * 2 + (lane & 1)] =
                            __float2half_rn(p);
                    }
                }
                const int lane_f = (((lane >> 1) & 3) << 2) | ((lane >> 3) & 3);
                uint32_t *vwords_s = reinterpret_cast<uint32_t *>(sm.v);
#pragma unroll
                for (int m = 0; m < 4; ++m)
                {
                    const int cw = warp * 4 + m;
                    const int sw = cw ^ lane_f;
                    const uint16_t *wa = reinterpret_cast<const uint16_t *>(&kpre[2 * m]);
                    const uint16_t *wb = reinterpret_cast<const uint16_t *>(&kpre[2 * m + 1]);
                    uint32_t *vbase = vwords_s + lane * 16 + sw;
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                    {
                        const uint32_t packed = static_cast<uint32_t>(wa[q]) |
                                                (static_cast<uint32_t>(wb[q]) << 16);
                        vbase[q * 512] = packed;
                    }
                }
                if (tile + 1 < ntiles)
                {
                    const int nb = base_cell + BN;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        const int s = nb + warp * 8 + j;
                        uint4 val = make_uint4(0u, 0u, 0u, 0u);
                        if (s < width)
                        {
                            const int cell = (idrow == nullptr) ? s : idrow[s];
                            val = *reinterpret_cast<const uint4 *>(
                                ck + static_cast<size_t>(cell) * 256u + static_cast<size_t>(lane) * 8u);
                        }
                        kpre[j] = val;
                    }
                }
#pragma unroll
                                __syncthreads();
                if (tile + 1 < ntiles && tid < BN)
                {
                    const int sn = (tile + 1) * BN + tid;
                    s_ids[tid] = (sn < width)
                                     ? ((idrow == nullptr) ? sn : idrow[sn])
                                     : 0;
                }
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
                        const int psw = ((ck0 >> 1) + tig) ^ (((g >> 1) & 3) << 2);
                        const uint32_t a0 = reinterpret_cast<const uint32_t *>(sP)[g * (BN / 2) + psw];
                        const int vsw = (((ck0 >> 3) ^ (g >> 1)) << 2) |
                                        (tig ^ (nt & 3));
                        const uint32_t b0 = vwords[base_vw + nt * 128 + vsw];
                        mma_f16_m16n8k8_acc2(o_acc[nt][0], o_acc[nt][1], a0, 0u, b0);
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

        __global__ void __launch_bounds__(128) qsa_attention_dense_tc2_batch_kernel(
            const float *__restrict__ q, const float *__restrict__ gate_sig,
            const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
            int base_pos, int cap, int8_t *__restrict__ out_q,
            uint16_t *__restrict__ out_d, int T)
        {
            constexpr int BN = 32;
            constexpr int KSTRIDE = 264;
            constexpr int VSTRIDE = BN;
            const int pair = static_cast<int>(blockIdx.x);
            const int t0 = pair * 2;
            const int t1 = t0 + 1;
            if (t0 >= T)
                return;
            const bool has1 = (t1 < T);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int w0 = min(base_pos + t0 + 1, cap);
            const int w1 = has1 ? min(base_pos + t1 + 1, cap) : 0;
            const int width = has1 ? w1 : w0;
            const float *qt0 = q + static_cast<size_t>(t0) * 2048u;
            const float *qt1 = has1 ? (q + static_cast<size_t>(t1) * 2048u) : qt0;
            uint32_t qa0[32];
            uint32_t qa1[32];
#pragma unroll
            for (int ks = 0; ks < 32; ++ks)
            {
                const int d0 = (2 * tig) * 32 + ks;
                const int d1 = (2 * tig + 1) * 32 + ks;
                const __half2 hv0 = __floats2half2_rn(qt0[g * 256 + d0], qt0[g * 256 + d1]);
                qa0[ks] = *reinterpret_cast<const uint32_t *>(&hv0);
                if (has1)
                {
                    const __half2 hv1 = __floats2half2_rn(qt1[g * 256 + d0], qt1[g * 256 + d1]);
                    qa1[ks] = *reinterpret_cast<const uint32_t *>(&hv1);
                }
                else
                    qa1[ks] = 0u;
            }
            __shared__ __align__(16) union SharedKV
            {
                __half k[BN][KSTRIDE];
                __half v[256][VSTRIDE];
                float o[2][8][256];
            } sm;
            __shared__ __align__(16) __half sP[2][8][BN];
            __shared__ float sS[2][8][BN];
            __shared__ float sM[2][8];
            __shared__ float sL[2][8];
            __shared__ float sAlpha[2][8];
            float o_acc0[8][4];
            float o_acc1[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                o_acc0[nt][0] = o_acc0[nt][1] = o_acc0[nt][2] = o_acc0[nt][3] = 0.0f;
                o_acc1[nt][0] = o_acc1[nt][1] = o_acc1[nt][2] = o_acc1[nt][3] = 0.0f;
            }
            const uint32_t *vwords = reinterpret_cast<const uint32_t *>(sm.v);
            const int base_vw = warp * 1024 + g * 16;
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
                        val = *reinterpret_cast<const uint4 *>(
                            ck + static_cast<size_t>(s) * 256u + static_cast<size_t>(seg) * 8u);
                    *reinterpret_cast<uint4 *>(&sm.k[c][seg * 8]) = val;
                }
                __syncthreads();
                float sa0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sb0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sa1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int kcell = warp * 8 + g;
#pragma unroll
                for (int ks = 0; ks < 32; ks += 2)
                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][ks * 8 + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(
                        &sm.k[kcell][(ks + 1) * 8 + 2 * tig]);
                    mma_f16_m16n8k8(sa0, qa0[ks], 0u, b0);
                    mma_f16_m16n8k8(sb0, qa0[ks + 1], 0u, b1);
                    mma_f16_m16n8k8(sa1, qa1[ks], 0u, b0);
                    mma_f16_m16n8k8(sb1, qa1[ks + 1], 0u, b1);
                }
                const int c0 = warp * 8 + 2 * tig;
                const float sc00 = (sa0[0] + sb0[0]) * 0.0625f;
                const float sc01 = (sa0[1] + sb0[1]) * 0.0625f;
                const float sc10 = (sa1[0] + sb1[0]) * 0.0625f;
                const float sc11 = (sa1[1] + sb1[1]) * 0.0625f;
                const int sfg = (g & 1) | (((g >> 1) & 3) << 3);
                const int swc = c0 ^ sfg;
                float *sSf = reinterpret_cast<float *>(sS);
                sSf[(0 * 8 + g) * BN + swc] = (base_cell + c0 < w0) ? sc00 : -INFINITY;
                sSf[(0 * 8 + g) * BN + (swc ^ 1)] =
                    (base_cell + c0 + 1 < w0) ? sc01 : -INFINITY;
                sSf[(1 * 8 + g) * BN + swc] = (base_cell + c0 < w1) ? sc10 : -INFINITY;
                sSf[(1 * 8 + g) * BN + (swc ^ 1)] =
                    (base_cell + c0 + 1 < w1) ? sc11 : -INFINITY;
                __syncthreads();
#pragma unroll
                for (int tok = 0; tok < 2; ++tok)
                {
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const int h = warp * 2 + r;
                        const int sfh = (h & 1) | (((h >> 1) & 3) << 3);
                        const float sc =
                            reinterpret_cast<const float *>(sS)[(tok * 8 + h) * BN +
                                                                (lane ^ sfh)];
                        float mx = sc;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                        const float Mold = (tile == 0) ? -INFINITY : sM[tok][h];
                        const float Lold = (tile == 0) ? 0.0f : sL[tok][h];
                        const float Mnew = fmaxf(Mold, mx);
                        const float alpha = (Mold == -INFINITY) ? 0.0f : __expf(Mold - Mnew);
                        const float p = (sc == -INFINITY) ? 0.0f : __expf(sc - Mnew);
                        float psum = p;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            psum += __shfl_xor_sync(0xffffffffu, psum, off);
                        if (lane == 0)
                        {
                            sM[tok][h] = Mnew;
                            sL[tok][h] = Lold * alpha + psum;
                            sAlpha[tok][h] = alpha;
                        }
                        {
                            const int swp = (lane >> 1) ^ (((h >> 1) & 3) << 2);
                            reinterpret_cast<__half *>(sP)[(tok * 8 + h) * BN +
                                                           swp * 2 + (lane & 1)] =
                                __float2half_rn(p);
                        }
                    }
                }
                {
                    const int seg = lane;
                    const int lane_f =
                        (((lane >> 1) & 3) << 2) | ((lane >> 3) & 3);
                    uint32_t *vw = reinterpret_cast<uint32_t *>(sm.v);
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                    {
                        const int cA = warp * 8 + 2 * m;
                        const int cB = cA + 1;
                        const int sA = base_cell + cA;
                        const int sB = base_cell + cB;
                        uint4 rawA = make_uint4(0u, 0u, 0u, 0u);
                        uint4 rawB = make_uint4(0u, 0u, 0u, 0u);
                        if (sA < width)
                            rawA = *reinterpret_cast<const uint4 *>(
                                cv + static_cast<size_t>(sA) * 256u +
                                static_cast<size_t>(seg) * 8u);
                        if (sB < width)
                            rawB = *reinterpret_cast<const uint4 *>(
                                cv + static_cast<size_t>(sB) * 256u +
                                static_cast<size_t>(seg) * 8u);
                        const uint16_t *wa = reinterpret_cast<const uint16_t *>(&rawA);
                        const uint16_t *wb = reinterpret_cast<const uint16_t *>(&rawB);
                        const int sw = (warp * 4 + m) ^ lane_f;
                        uint32_t *vbase = vw + lane * 16 + sw;
#pragma unroll
                        for (int q = 0; q < 8; ++q)
                        {
                            const uint32_t packed =
                                static_cast<uint32_t>(wa[q]) |
                                (static_cast<uint32_t>(wb[q]) << 16);
                            vbase[q * 512] = packed;
                        }
                    }
                }
                __syncthreads();
                const float alpha0 = sAlpha[0][g];
                const float alpha1 = sAlpha[1][g];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    o_acc0[nt][0] *= alpha0;
                    o_acc0[nt][1] *= alpha0;
                    o_acc1[nt][0] *= alpha1;
                    o_acc1[nt][1] *= alpha1;
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    const int dim0 = warp * 64 + nt * 8;
#pragma unroll
                    for (int ck0 = 0; ck0 < BN; ck0 += 8)
                    {
                        const int psw = ((ck0 >> 1) + tig) ^
                                        (((g >> 1) & 3) << 2);
                        const uint32_t a00 =
                            reinterpret_cast<const uint32_t *>(sP)[(0 * 8 + g) * (BN / 2) + psw];
                        const uint32_t a10 =
                            reinterpret_cast<const uint32_t *>(sP)[(1 * 8 + g) * (BN / 2) + psw];
                        const int vsw = (((ck0 >> 3) ^ (g >> 1)) << 2) |
                                        (tig ^ (nt & 3));
                        const uint32_t b0 = vwords[base_vw + nt * 128 + vsw];
                        mma_f16_m16n8k8(o_acc0[nt], a00, 0u, b0);
                        mma_f16_m16n8k8(o_acc1[nt], a10, 0u, b0);
                    }
                }
            }
            __syncthreads();
            const float inv_l0 = 1.0f / sL[0][g];
            const float inv_l1 = has1 ? (1.0f / sL[1][g]) : 0.0f;
            float *sO = &sm.o[0][0][0];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
            {
                const int dim0 = warp * 64 + nt * 8;
                const int d = dim0 + 2 * tig;
                sO[g * 256 + d] = o_acc0[nt][0] * inv_l0;
                sO[g * 256 + d + 1] = o_acc0[nt][1] * inv_l0;
                sO[8 * 256 + g * 256 + d] = o_acc1[nt][0] * inv_l1;
                sO[8 * 256 + g * 256 + d + 1] = o_acc1[nt][1] * inv_l1;
            }
            __syncthreads();
            const float *gt0 = gate_sig + static_cast<size_t>(t0) * 2048u;
            int8_t *oq0 = out_q + static_cast<size_t>(t0) * 2048u;
            uint16_t *od0 = out_d + static_cast<size_t>(t0) * 64u;
            const float *gt1 = has1 ? (gate_sig + static_cast<size_t>(t1) * 2048u) : gt0;
            int8_t *oq1 = has1 ? (out_q + static_cast<size_t>(t1) * 2048u) : oq0;
            uint16_t *od1 = has1 ? (out_d + static_cast<size_t>(t1) * 64u) : od0;
            for (int blk = warp; blk < 64; blk += 4)
            {
                const int h = blk >> 3;
                const int b = blk & 7;
                const int d = b * 32 + lane;
                const float v0 = sO[h * 256 + d] * gt0[h * 256 + d];
                write_split_block_from_warp(v0, lane, oq0 + h * 256 + b * 32, od0 + h * 8 + b);
                if (has1)
                {
                    const float v1 = sO[8 * 256 + h * 256 + d] * gt1[h * 256 + d];
                    write_split_block_from_warp(v1, lane, oq1 + h * 256 + b * 32, od1 + h * 8 + b);
                }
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
            qsa_norm_rope_256(qf + h * 512, q_norm, pos, buf, red, tid, lane, warp);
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
            qsa_norm_rope_256(k, k_norm, pos, buf, red, tid, lane, warp);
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
                qsa_attn8_step(qv, ck, cv, off, m, l, acc);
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
        if (T > 16)
            qsa_attention_dense_tc2_batch_kernel<<<(T + 1) / 2, 128, 0, stream>>>(
                q, gate_sig, static_cast<const uint16_t *>(cache_k_half),
                static_cast<const uint16_t *>(cache_v_half), base_pos,
                kQsaSelectionWidth, out_q, out_d, T);
        else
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
