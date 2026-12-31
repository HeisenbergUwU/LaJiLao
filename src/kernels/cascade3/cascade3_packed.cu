// Cascade-3 packed-weight fast paths: aligned Q5_0/Q8_0 arrays, repack at load,
// GEMV, expert MoE GEMV, and FP16 dequant for batched prefill.
#include "cascade3_common.cuh"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"
#include "lajilao/kernels/qwen4/qwen4_linear.hpp"

namespace lajilao::models::cascade3::kernels
{
    namespace
    {
        __device__ __forceinline__ void load_xq_shared(const Q81 *xq, int nb, int tid,
                                                       int nthreads, Q81 *sh,
                                                       int *)
        {
            for (int i = tid; i < nb; i += nthreads)
                sh[i] = xq[i];
        }

        __device__ __forceinline__ float dot_q5_packed_block(const uint8_t *dptr,
                                                             const uint8_t *qhptr,
                                                             const uint8_t *qsptr,
                                                             const Q81 *act, int)
        {
            const float dw =
                f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t *>(dptr)));
            const float dx = f16_bits_to_f32(act->d);
            const uint32_t qh = __ldg(reinterpret_cast<const uint32_t *>(qhptr));
            const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(qsptr));
            const uint32_t sw[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t *aw = reinterpret_cast<const uint32_t *>(act->qs);
            int dot = 0;
            int dsum = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t lo = sw[g] & 0x0F0F0F0Fu;
                const uint32_t hi = (sw[g] >> 4) & 0x0F0F0F0Fu;
                const uint32_t w0 = lo | spread_high_bits((qh >> (4 * g)) & 0xFu);
                const uint32_t w1 =
                    hi | spread_high_bits((qh >> (16 + 4 * g)) & 0xFu);
                const uint32_t a0 = aw[g];
                const uint32_t a1 = aw[4 + g];
                dot = __dp4a(static_cast<int>(w0), static_cast<int>(a0), dot);
                dot = __dp4a(static_cast<int>(w1), static_cast<int>(a1), dot);
                dsum = __dp4a(0x01010101, static_cast<int>(a0), dsum);
                dsum = __dp4a(0x01010101, static_cast<int>(a1), dsum);
            }
            return dw * dx * static_cast<float>(dot - 16 * dsum);
        }

        __device__ __forceinline__ float dot_q8_packed_block(const int8_t *qptr,
                                                             const uint16_t *dptr,
                                                             const Q81 *act)
        {
            const float dw = f16_bits_to_f32(__ldg(dptr));
            const float dx = f16_bits_to_f32(act->d);
            const uint4 q0 = __ldg(reinterpret_cast<const uint4 *>(qptr));
            const uint4 q1 = __ldg(reinterpret_cast<const uint4 *>(qptr) + 1);
            const uint32_t *aw = reinterpret_cast<const uint32_t *>(act->qs);
            int dot = 0;
            dot = __dp4a(static_cast<int>(q0.x), static_cast<int>(aw[0]), dot);
            dot = __dp4a(static_cast<int>(q0.y), static_cast<int>(aw[1]), dot);
            dot = __dp4a(static_cast<int>(q0.z), static_cast<int>(aw[2]), dot);
            dot = __dp4a(static_cast<int>(q0.w), static_cast<int>(aw[3]), dot);
            dot = __dp4a(static_cast<int>(q1.x), static_cast<int>(aw[4]), dot);
            dot = __dp4a(static_cast<int>(q1.y), static_cast<int>(aw[5]), dot);
            dot = __dp4a(static_cast<int>(q1.z), static_cast<int>(aw[6]), dot);
            dot = __dp4a(static_cast<int>(q1.w), static_cast<int>(aw[7]), dot);
            return dw * dx * static_cast<float>(dot);
        }

        __global__ void __launch_bounds__(256) repack_q5_0_kernel(
            const uint8_t *__restrict__ raw, uint16_t *__restrict__ d,
            uint32_t *__restrict__ qh, uint8_t *__restrict__ qs, int64_t n_blocks)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_blocks)
                return;
            const uint8_t *src = raw + static_cast<size_t>(idx) * kQ5BlockBytes;
            d[idx] = load_u16_unaligned(src);
            qh[idx] = load_u32_unaligned(src + 2);
            const uint4 qv = make_uint4(load_u32_unaligned(src + 6),
                                        load_u32_unaligned(src + 10),
                                        load_u32_unaligned(src + 14),
                                        load_u32_unaligned(src + 18));
            *reinterpret_cast<uint4 *>(qs + static_cast<size_t>(idx) * 16u) = qv;
        }

        __global__ void __launch_bounds__(256) repack_q8_0_kernel(
            const uint8_t *__restrict__ raw, int8_t *__restrict__ q,
            uint16_t *__restrict__ d, int64_t n_blocks)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_blocks)
                return;
            const uint8_t *src = raw + static_cast<size_t>(idx) * kQ8BlockBytes;
            d[idx] = load_u16_unaligned(src);
            uint8_t *dst = reinterpret_cast<uint8_t *>(q) + static_cast<size_t>(idx) * 32u;
            uint32_t *dw = reinterpret_cast<uint32_t *>(dst);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dw[i] = load_u32_unaligned(src + 2 + i * 4);
        }

        // Dense packed GEMV: one warp per row; activation cached in shared memory.
        template <int Quant, bool Add>
        __global__ void __launch_bounds__(256) gemv_matrix_packed_kernel(
            const MatrixView m, const Q81 *__restrict__ xq, float *__restrict__ y,
            int32_t *sflag, const int32_t *s_epoch_dev, int32_t s_epoch,
            int32_t *scounter)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            __shared__ Q81 sh_xq[128];
            load_xq_shared(xq, nb, static_cast<int>(threadIdx.x), 256, sh_xq,
                           nullptr);
            __syncthreads();
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            const bool valid = row < m.N;
            float acc = 0.0f;
            if (valid)
            {
                if constexpr (Quant == 6)
                {
                    const uint8_t *dr = m.d + static_cast<size_t>(row) * nb * 2;
                    const uint8_t *qhr = m.qh + static_cast<size_t>(row) * nb * 4;
                    const uint8_t *qsr = m.qs + static_cast<size_t>(row) * nb * 16;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4,
                                                   qsr + b * 16, sh_xq + b, 0);
                }
                else
                {
                    const int8_t *qr = m.q + static_cast<size_t>(row) * m.K;
                    const uint16_t *d8r = m.d8 + static_cast<size_t>(row) * nb;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q8_packed_block(qr + b * 32, d8r + b, sh_xq + b);
                }
                acc = warp_sum_all(acc);
                if (lane == 0)
                    y[row] = Add ? (y[row] + acc) : acc;
            }
            if (sflag)
            {
                if (valid && lane == 0)
                    __threadfence_system();
                __syncthreads();
                signal_grid_done_c3(sflag, s_epoch_dev, s_epoch, scounter);
            }
#else
            (void)m; (void)xq; (void)y; (void)sflag; (void)s_epoch_dev; (void)s_epoch;
            (void)scounter;
#endif
        }

        __device__ __forceinline__ float dot_packed_row(
            const MatrixView &m, int row, const Q81 *sh_xq)
        {
            const int nb = m.K / 32;
            float acc = 0.0f;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            if (m.quant == 6)
            {
                const uint8_t *dr = m.d + static_cast<size_t>(row) * nb * 2;
                const uint8_t *qhr = m.qh + static_cast<size_t>(row) * nb * 4;
                const uint8_t *qsr = m.qs + static_cast<size_t>(row) * nb * 16;
                for (int b = lane; b < nb; b += 32)
                    acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4, qsr + b * 16,
                                               sh_xq + b, 0);
            }
            else
            {
                const int8_t *qr = m.q + static_cast<size_t>(row) * m.K;
                const uint16_t *d8r = m.d8 + static_cast<size_t>(row) * nb;
                for (int b = lane; b < nb; b += 32)
                    acc += dot_q8_packed_block(qr + b * 32, d8r + b, sh_xq + b);
            }
            return warp_sum_all(acc);
        }

        __global__ void __launch_bounds__(256) gemv_attn_qkv_tp_kernel(
            const MatrixView mq, const MatrixView mk, const MatrixView mv,
            const Q81 *__restrict__ xq, float *__restrict__ qout,
            float *__restrict__ kout, float *__restrict__ vout)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = mq.K / 32;
            __shared__ Q81 sh_xq[128];
            for (int i = static_cast<int>(threadIdx.x); i < nb; i += 256)
                sh_xq[i] = xq[i];
            __syncthreads();
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            const int rq = mq.N;
            const int rk = mk.N;
            if (row < rq)
            {
                const float v = dot_packed_row(mq, row, sh_xq);
                if (lane == 0)
                    qout[row] = v;
            }
            else if (row < rq + rk)
            {
                const float v = dot_packed_row(mk, row - rq, sh_xq);
                if (lane == 0)
                    kout[row - rq] = v;
            }
            else if (row < rq + rk + mv.N)
            {
                const float v = dot_packed_row(mv, row - rq - rk, sh_xq);
                if (lane == 0)
                    vout[row - rq - rk] = v;
            }
#else
            (void)mq; (void)mk; (void)mv; (void)xq; (void)qout; (void)kout; (void)vout;
#endif
        }

        // Fused up-projection + relu^2 + Q8_1 quantization: each 1024-thread
        // block computes 32 output rows (one warp per row) and quantizes the
        // 32 relu^2 values into one Q8_1 block, removing the separate f32
        // intermediate and quantization kernel.
        template <int Quant>
        __global__ void __launch_bounds__(1024) gemv_up_relu2_q8_kernel(
            const MatrixView m, const Q81 *__restrict__ xq, Q81 *__restrict__ out_q)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            __shared__ Q81 sh_xq[128];
            __shared__ float srow[32];
            load_xq_shared(xq, nb, static_cast<int>(threadIdx.x), 1024, sh_xq,
                           nullptr);
            __syncthreads();
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row = static_cast<int>(blockIdx.x) * 32 + warp;
            float acc = 0.0f;
            if (row < m.N)
            {
                if constexpr (Quant == 6)
                {
                    const uint8_t *dr = m.d + static_cast<size_t>(row) * nb * 2;
                    const uint8_t *qhr = m.qh + static_cast<size_t>(row) * nb * 4;
                    const uint8_t *qsr = m.qs + static_cast<size_t>(row) * nb * 16;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4,
                                                   qsr + b * 16, sh_xq + b, 0);
                }
                else
                {
                    const int8_t *qr = m.q + static_cast<size_t>(row) * m.K;
                    const uint16_t *d8r = m.d8 + static_cast<size_t>(row) * nb;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q8_packed_block(qr + b * 32, d8r + b, sh_xq + b);
                }
                acc = warp_sum_all(acc);
                if (lane == 0)
                {
                    const float a = acc > 0.0f ? acc : 0.0f;
                    srow[warp] = a * a;
                }
            }
            __syncthreads();
            if (warp == 0)
            {
                Q81 *dst = out_q + blockIdx.x;
                const int out_idx = static_cast<int>(blockIdx.x) * 32 + lane;
                const float v = out_idx < m.N ? srow[lane] : 0.0f;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                const float d = amax / 127.0f;
                const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
                int q = 0;
                if (amax > 0.0f)
                {
                    float qf = rintf(v * inv_d);
                    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                    q = static_cast<int>(qf);
                }
                dst->qs[lane] = static_cast<int8_t>(q);
                float sum = static_cast<float>(q);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                if (lane == 0)
                {
                    dst->d = f32_to_f16_bits(d);
                    const float s = d * sum;
                    dst->s = f32_to_f16_bits(fminf(fmaxf(s, -65504.0f), 65504.0f));
                }
            }
#else
            (void)m; (void)xq; (void)out_q;
#endif
        }

        template <int Quant>
        __global__ void __launch_bounds__(1024) moe_up_relu2_q8_kernel(
            const MatrixView m, const Q81 *__restrict__ xq,
            const int32_t *__restrict__ ids, Q81 *__restrict__ out_q, int topk)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            __shared__ Q81 sh_xq[128];
            __shared__ float srow[32];
            load_xq_shared(xq, nb, static_cast<int>(threadIdx.x), 1024, sh_xq,
                           nullptr);
            __syncthreads();
            const int slot = static_cast<int>(blockIdx.y);
            if (slot >= topk)
                return;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int row = static_cast<int>(blockIdx.x) * 32 + warp;
            const int expert = ids[slot];
            float acc = 0.0f;
            if (row < m.N)
            {
                if constexpr (Quant == 6)
                {
                    const uint8_t *dr = m.d + static_cast<size_t>(expert) * m.stride_d +
                                        static_cast<size_t>(row) * nb * 2;
                    const uint8_t *qhr = m.qh +
                                         static_cast<size_t>(expert) * m.stride_qh +
                                         static_cast<size_t>(row) * nb * 4;
                    const uint8_t *qsr = m.qs +
                                         static_cast<size_t>(expert) * m.stride_qs +
                                         static_cast<size_t>(row) * nb * 16;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4,
                                                   qsr + b * 16, sh_xq + b, 0);
                }
                else
                {
                    const int8_t *qr = m.q +
                                       static_cast<size_t>(expert) * m.stride_q +
                                       static_cast<size_t>(row) * m.K;
                    const uint16_t *d8r = m.d8 +
                                          static_cast<size_t>(expert) * m.stride_d8 +
                                          static_cast<size_t>(row) * nb;
                    for (int b = lane; b < nb; b += 32)
                        acc += dot_q8_packed_block(qr + b * 32, d8r + b, sh_xq + b);
                }
                acc = warp_sum_all(acc);
                if (lane == 0)
                {
                    const float a = acc > 0.0f ? acc : 0.0f;
                    srow[warp] = a * a;
                }
            }
            __syncthreads();
            if (warp == 0)
            {
                const int nblocks = m.N / 32;
                Q81 *dst = out_q + static_cast<size_t>(slot) * nblocks + blockIdx.x;
                const int out_idx = static_cast<int>(blockIdx.x) * 32 + lane;
                const float v = out_idx < m.N ? srow[lane] : 0.0f;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                const float d = amax / 127.0f;
                const float inv_d = (amax > 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
                int q = 0;
                if (amax > 0.0f)
                {
                    float qf = rintf(v * inv_d);
                    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                    q = static_cast<int>(qf);
                }
                dst->qs[lane] = static_cast<int8_t>(q);
                float sum = static_cast<float>(q);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                if (lane == 0)
                {
                    dst->d = f32_to_f16_bits(d);
                    const float s = d * sum;
                    dst->s = f32_to_f16_bits(fminf(fmaxf(s, -65504.0f), 65504.0f));
                }
            }
#else
            (void)m; (void)xq; (void)ids; (void)out_q; (void)topk;
#endif
        }

        // Fused Mamba ssm_in Q5_0 GEMV epilogue: z/dt rows stay in proj,
        // xBC rows apply depthwise conv+SiLU into conv_out and advance hist.
        __global__ void __launch_bounds__(256) gemv_mamba_in_q5_tp_kernel(
            const MatrixView m, const Q81 *__restrict__ xq, float *__restrict__ proj,
            float *__restrict__ conv_out, const float *__restrict__ conv_w,
            const float *__restrict__ conv_b, float *__restrict__ hist, int inner,
            int conv_dim)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            __shared__ Q81 sh_xq[128];
            load_xq_shared(xq, nb, static_cast<int>(threadIdx.x), 256, sh_xq, nullptr);
            __syncthreads();
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= m.N)
                return;
            const uint8_t *dr = m.d + static_cast<size_t>(row) * nb * 2;
            const uint8_t *qhr = m.qh + static_cast<size_t>(row) * nb * 4;
            const uint8_t *qsr = m.qs + static_cast<size_t>(row) * nb * 16;
            float acc = 0.0f;
            for (int b = lane; b < nb; b += 32)
                acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4, qsr + b * 16,
                                           sh_xq + b, 0);
            acc = warp_sum_all(acc);
            if (lane == 0)
            {
                if (row >= inner && row < inner + conv_dim)
                {
                    const int ch = row - inner;
                    const float h0 = hist[ch];
                    const float h1 = hist[conv_dim + ch];
                    const float h2 = hist[2 * conv_dim + ch];
                    const float *w = conv_w + static_cast<size_t>(ch) * 4;
                    const float v = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * acc +
                                    conv_b[ch];
                    hist[ch] = h1;
                    hist[conv_dim + ch] = h2;
                    hist[2 * conv_dim + ch] = acc;
                    conv_out[ch] = silu_f(v);
                }
                else
                {
                    proj[row] = acc;
                }
            }
#else
            (void)m; (void)xq; (void)proj; (void)conv_out; (void)conv_w; (void)conv_b;
            (void)hist; (void)inner; (void)conv_dim;
#endif
        }

        // Word-per-lane packed GEMV (8 lanes per row, 4 rows per warp) for
        // small-K / low-row matrices is covered by one-warp-per-row above.

        template <int Quant>
        __global__ void __launch_bounds__(256) moe_up_packed_kernel(
            const MatrixView m, const Q81 *__restrict__ xq,
            const int32_t *__restrict__ ids, float *__restrict__ out, int topk)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            __shared__ Q81 sh_xq[128];
            load_xq_shared(xq, nb, static_cast<int>(threadIdx.x), 256, sh_xq,
                           nullptr);
            __syncthreads();
            const int slot = static_cast<int>(blockIdx.y);
            if (slot >= topk)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= m.N)
                return;
            const int expert = ids[slot];
            float acc = 0.0f;
            if constexpr (Quant == 6)
            {
                const uint8_t *dr = m.d + static_cast<size_t>(expert) * m.stride_d +
                                    static_cast<size_t>(row) * nb * 2;
                const uint8_t *qhr = m.qh + static_cast<size_t>(expert) * m.stride_qh +
                                     static_cast<size_t>(row) * nb * 4;
                const uint8_t *qsr = m.qs + static_cast<size_t>(expert) * m.stride_qs +
                                     static_cast<size_t>(row) * nb * 16;
                for (int b = lane; b < nb; b += 32)
                    acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4, qsr + b * 16,
                                               sh_xq + b, 0);
            }
            else
            {
                const int8_t *qr = m.q + static_cast<size_t>(expert) * m.stride_q +
                                   static_cast<size_t>(row) * m.K;
                const uint16_t *d8r = m.d8 +
                                      static_cast<size_t>(expert) * m.stride_d8 +
                                      static_cast<size_t>(row) * nb;
                for (int b = lane; b < nb; b += 32)
                    acc += dot_q8_packed_block(qr + b * 32, d8r + b, sh_xq + b);
            }
            acc = warp_sum_all(acc);
            if (lane == 0)
                out[slot * m.N + row] = acc;
#else
            (void)m; (void)xq; (void)ids; (void)out; (void)topk;
#endif
        }

        template <int Quant, bool Add>
        __global__ void __launch_bounds__(256) moe_down_packed_kernel(
            const MatrixView m, const Q81 *__restrict__ acts_q8,
            const int32_t *__restrict__ ids, const float *__restrict__ wts,
            const float *__restrict__ shared_out, float *__restrict__ y, int topk,
            int32_t *sflag, const int32_t *s_epoch_dev, int32_t s_epoch,
            int32_t *scounter)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int nb = m.K / 32;
            extern __shared__ Q81 sh_act[];
            const int total_blocks = topk * nb;
            load_xq_shared(acts_q8, total_blocks, static_cast<int>(threadIdx.x), 256,
                           sh_act, nullptr);
            __syncthreads();
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            const bool valid = row < m.N;
            float total_lane = 0.0f;
            if (valid)
            {
                for (int slot = 0; slot < topk; ++slot)
                {
                    const int expert = ids[slot];
                    const Q81 *act = sh_act + static_cast<size_t>(slot) * nb;
                    float acc = 0.0f;
                    if constexpr (Quant == 6)
                    {
                        const uint8_t *dr = m.d + static_cast<size_t>(expert) * m.stride_d +
                                            static_cast<size_t>(row) * nb * 2;
                        const uint8_t *qhr = m.qh +
                                             static_cast<size_t>(expert) * m.stride_qh +
                                             static_cast<size_t>(row) * nb * 4;
                        const uint8_t *qsr = m.qs +
                                             static_cast<size_t>(expert) * m.stride_qs +
                                             static_cast<size_t>(row) * nb * 16;
                        for (int b = lane; b < nb; b += 32)
                            acc += dot_q5_packed_block(dr + b * 2, qhr + b * 4,
                                                       qsr + b * 16, act + b, 0);
                    }
                    else
                    {
                        const int8_t *qr = m.q +
                                           static_cast<size_t>(expert) * m.stride_q +
                                           static_cast<size_t>(row) * m.K;
                        const uint16_t *d8r = m.d8 +
                                              static_cast<size_t>(expert) * m.stride_d8 +
                                              static_cast<size_t>(row) * nb;
                        for (int b = lane; b < nb; b += 32)
                            acc += dot_q8_packed_block(qr + b * 32, d8r + b, act + b);
                    }
                    total_lane = fmaf(wts[slot], acc, total_lane);
                }
            }
            const float total = warp_sum_all(total_lane);
            if (valid && lane == 0)
                y[row] = (Add ? y[row] : 0.0f) + total +
                         (shared_out ? shared_out[row] : 0.0f);
            if (sflag)
            {
                if (valid && lane == 0)
                    __threadfence_system();
                __syncthreads();
                signal_grid_done_c3(sflag, s_epoch_dev, s_epoch, scounter);
            }
#else
            (void)m; (void)acts_q8; (void)ids; (void)wts; (void)shared_out; (void)y;
            (void)topk; (void)sflag; (void)s_epoch_dev; (void)s_epoch; (void)scounter;
#endif
        }

        __global__ void __launch_bounds__(256) dequant_q5_packed_f16_kernel(
            const uint8_t *__restrict__ dbits, const uint8_t *__restrict__ qhbits,
            const uint8_t *__restrict__ qsbits, uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
            if (blk >= n_blocks)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const float d = f16_bits_to_f32(
                *reinterpret_cast<const uint16_t *>(dbits + blk * 2));
            const uint32_t qh =
                *reinterpret_cast<const uint32_t *>(qhbits + blk * 4);
            const uint8_t *qs = qsbits + blk * 16;
            const int nib = (lane < 16) ? (qs[lane] & 0x0F) : (qs[lane - 16] >> 4);
            const int val = (nib | (((qh >> lane) & 1u) << 4)) - 16;
            dst[blk * 32 + lane] = f32_to_f16_bits(d * static_cast<float>(val));
        }

        __global__ void __launch_bounds__(256) dequant_q8_packed_f16_kernel(
            const int8_t *__restrict__ q, const uint16_t *__restrict__ d,
            uint16_t *__restrict__ dst, int64_t n_blocks)
        {
            const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
            if (blk >= n_blocks)
                return;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const float dw = f16_bits_to_f32(d[blk]);
            const float v = dw * static_cast<float>(q[blk * 32 + lane]);
            dst[blk * 32 + lane] = f32_to_f16_bits(v);
        }
    } // namespace

    void repack_q5_0_device(const void *raw, uint8_t *d, uint8_t *qh, uint8_t *qs,
                            int64_t n_blocks, int device, cudaStream_t stream)
    {
        set_device(device);
        const unsigned grid = static_cast<unsigned>((n_blocks + 255) / 256);
        repack_q5_0_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), reinterpret_cast<uint16_t *>(d),
            reinterpret_cast<uint32_t *>(qh), qs, n_blocks);
        check_launch(cudaGetLastError(), "repack_q5_0_device", device);
    }

    void repack_q8_0_device(const void *raw, int8_t *q, uint16_t *d, int64_t n_blocks,
                            int device, cudaStream_t stream)
    {
        set_device(device);
        const unsigned grid = static_cast<unsigned>((n_blocks + 255) / 256);
        repack_q8_0_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), q, d, n_blocks);
        check_launch(cudaGetLastError(), "repack_q8_0_device", device);
    }

    void gemv_up_relu2_q8(const MatrixView &m, const Q81 *xq, Q81 *out_q, int device,
                          cudaStream_t stream)
    {
        if (m.N % 32 != 0)
            throw std::invalid_argument("gemv_up_relu2_q8: N must be a multiple of 32");
        set_device(device);
        const unsigned grid = static_cast<unsigned>(m.N / 32);
        if (m.quant == 6)
            gemv_up_relu2_q8_kernel<6><<<grid, 1024, 0, stream>>>(m, xq, out_q);
        else if (m.quant == 8)
            gemv_up_relu2_q8_kernel<8><<<grid, 1024, 0, stream>>>(m, xq, out_q);
        else
            throw std::invalid_argument("gemv_up_relu2_q8: unsupported quant type");
        check_launch(cudaGetLastError(), "gemv_up_relu2_q8", device);
    }

    void moe_expert_up_relu2_q8(const MatrixView &m, const Q81 *xq, const int32_t *ids,
                                Q81 *out_q, int topk, int device, cudaStream_t stream)
    {
        if (m.N % 32 != 0)
            throw std::invalid_argument("moe_expert_up_relu2_q8: N multiple of 32 required");
        set_device(device);
        const dim3 grid(static_cast<unsigned>(m.N / 32), static_cast<unsigned>(topk));
        if (m.quant == 6)
            moe_up_relu2_q8_kernel<6><<<grid, 1024, 0, stream>>>(m, xq, ids, out_q, topk);
        else if (m.quant == 8)
            moe_up_relu2_q8_kernel<8><<<grid, 1024, 0, stream>>>(m, xq, ids, out_q, topk);
        else
            throw std::invalid_argument("moe_expert_up_relu2_q8: unsupported quant type");
        check_launch(cudaGetLastError(), "moe_expert_up_relu2_q8", device);
    }

    void gemv_mamba_in_q5_tp(const MatrixView &m, const Q81 *xq, float *proj,
                             float *conv_out, const float *conv_w, const float *conv_b,
                             float *hist, int inner, int conv_dim, int device,
                             cudaStream_t stream)
    {
        if (m.quant != 6)
            throw std::invalid_argument("gemv_mamba_in_q5_tp: Q5_0 required");
        set_device(device);
        gemv_mamba_in_q5_tp_kernel<<<(m.N + 7) / 8, 256, 0, stream>>>(
            m, xq, proj, conv_out, conv_w, conv_b, hist, inner, conv_dim);
        check_launch(cudaGetLastError(), "gemv_mamba_in_q5_tp", device);
    }

    void gemv_attn_qkv_tp(const MatrixView &mq, const MatrixView &mk,
                          const MatrixView &mv, const Q81 *xq, float *qout,
                          float *kout, float *vout, int device, cudaStream_t stream)
    {
        set_device(device);
        const int total = mq.N + mk.N + mv.N;
        gemv_attn_qkv_tp_kernel<<<(total + 7) / 8, 256, 0, stream>>>(
            mq, mk, mv, xq, qout, kout, vout);
        check_launch(cudaGetLastError(), "gemv_attn_qkv_tp", device);
    }

    void gemv_matrix(const MatrixView &m, const Q81 *xq, float *y, int device,
                     cudaStream_t stream, int32_t *signal_flag,
                     const int32_t *epoch_dev, int32_t epoch_scalar,
                     int32_t *signal_counter)
    {
        set_device(device);
        if (m.quant == 6)
            gemv_matrix_packed_kernel<6, false><<<(m.N + 7) / 8, 256, 0, stream>>>(
                m, xq, y, signal_flag, epoch_dev, epoch_scalar, signal_counter);
        else if (m.quant == 8)
            gemv_matrix_packed_kernel<8, false><<<(m.N + 7) / 8, 256, 0, stream>>>(
                m, xq, y, signal_flag, epoch_dev, epoch_scalar, signal_counter);
        else if (m.quant == 12 || m.quant == 13 || m.quant == 14)
        {
            if (signal_flag)
                ::lajilao::models::qwen4::kernels::gemv_kquant_signal(
                    m.quant, m.raw, xq, y, m.K, m.N, device, stream, signal_flag,
                    epoch_dev, epoch_scalar, signal_counter);
            else
                ::lajilao::models::qwen4::kernels::gemv_kquant(m.quant, m.raw, xq, y, m.K,
                                                                m.N, device, stream);
        }
        else
            throw std::invalid_argument("gemv_matrix: unsupported quant type " +
                                        std::to_string(m.quant));
        check_launch(cudaGetLastError(), "gemv_matrix", device);
    }

    bool gemv_matrix_add(const MatrixView &m, const Q81 *xq, float *y, int device,
                         cudaStream_t stream)
    {
        if (m.quant != 6 && m.quant != 8)
            return false;
        set_device(device);
        if (m.quant == 6)
            gemv_matrix_packed_kernel<6, true><<<(m.N + 7) / 8, 256, 0, stream>>>(
                m, xq, y, nullptr, nullptr, 0, nullptr);
        else
            gemv_matrix_packed_kernel<8, true><<<(m.N + 7) / 8, 256, 0, stream>>>(
                m, xq, y, nullptr, nullptr, 0, nullptr);
        check_launch(cudaGetLastError(), "gemv_matrix_add", device);
        return true;
    }

    void moe_expert_up_matrix(const MatrixView &m, const Q81 *xq, const int32_t *ids,
                              float *out, int topk, int device, cudaStream_t stream)
    {
        set_device(device);
        const dim3 grid((m.N + 7) / 8, topk);
        if (m.quant == 6)
            moe_up_packed_kernel<6><<<grid, 256, 0, stream>>>(m, xq, ids, out, topk);
        else if (m.quant == 8)
            moe_up_packed_kernel<8><<<grid, 256, 0, stream>>>(m, xq, ids, out, topk);
        else
            throw std::invalid_argument("moe_expert_up_matrix: unsupported quant type " +
                                        std::to_string(m.quant));
        check_launch(cudaGetLastError(), "moe_expert_up_matrix", device);
    }

    void moe_expert_down_matrix(const MatrixView &m, const Q81 *acts_q8,
                                const int32_t *ids, const float *wts,
                                const float *shared_out, float *y, int topk, int device,
                                cudaStream_t stream, int32_t *signal_flag,
                                const int32_t *epoch_dev, int32_t epoch_scalar,
                                int32_t *signal_counter)
    {
        set_device(device);
        const unsigned grid = static_cast<unsigned>((m.N + 7) / 8);
        const size_t shmem = static_cast<size_t>(topk) * (m.K / 32) * sizeof(Q81);
        if (m.quant == 6)
            moe_down_packed_kernel<6, false><<<grid, 256, shmem, stream>>>(
                m, acts_q8, ids, wts, shared_out, y, topk, signal_flag, epoch_dev,
                epoch_scalar, signal_counter);
        else if (m.quant == 8)
            moe_down_packed_kernel<8, false><<<grid, 256, shmem, stream>>>(
                m, acts_q8, ids, wts, shared_out, y, topk, signal_flag, epoch_dev,
                epoch_scalar, signal_counter);
        else
            throw std::invalid_argument("moe_expert_down_matrix: unsupported quant type " +
                                        std::to_string(m.quant));
        check_launch(cudaGetLastError(), "moe_expert_down_matrix", device);
    }

    void moe_expert_down_matrix_add(const MatrixView &m, const Q81 *acts_q8,
                                    const int32_t *ids, const float *wts,
                                    const float *shared_out, float *h, int topk,
                                    int device, cudaStream_t stream)
    {
        set_device(device);
        const unsigned grid = static_cast<unsigned>((m.N + 7) / 8);
        const size_t shmem = static_cast<size_t>(topk) * (m.K / 32) * sizeof(Q81);
        if (m.quant == 6)
            moe_down_packed_kernel<6, true><<<grid, 256, shmem, stream>>>(
                m, acts_q8, ids, wts, shared_out, h, topk, nullptr, nullptr, 0, nullptr);
        else if (m.quant == 8)
            moe_down_packed_kernel<8, true><<<grid, 256, shmem, stream>>>(
                m, acts_q8, ids, wts, shared_out, h, topk, nullptr, nullptr, 0, nullptr);
        else
            throw std::invalid_argument("moe_expert_down_matrix_add: unsupported quant type");
        check_launch(cudaGetLastError(), "moe_expert_down_matrix_add", device);
    }

    void dequant_matrix_to_f16(const MatrixView &m, int expert, uint16_t *dst, int device,
                               cudaStream_t stream)
    {
        set_device(device);
        const int64_t total = static_cast<int64_t>(m.K) * m.N;
        if (m.quant == 6 || m.quant == 8)
        {
            const int64_t n_blocks = total / 32;
            const unsigned grid = static_cast<unsigned>((n_blocks + 7) / 8);
            if (m.quant == 6)
                dequant_q5_packed_f16_kernel<<<grid, 256, 0, stream>>>(
                    m.d + static_cast<size_t>(expert) * m.stride_d,
                    m.qh + static_cast<size_t>(expert) * m.stride_qh,
                    m.qs + static_cast<size_t>(expert) * m.stride_qs, dst, n_blocks);
            else
                dequant_q8_packed_f16_kernel<<<grid, 256, 0, stream>>>(
                    m.q + static_cast<size_t>(expert) * m.stride_q,
                    m.d8 + static_cast<size_t>(expert) * m.stride_d8, dst, n_blocks);
        }
        else if (m.quant == 12 || m.quant == 13 || m.quant == 14)
        {
            if ((total % 256) != 0)
                throw std::invalid_argument("dequant_matrix_to_f16: k-quant needs multiple 256");
            dequant_to_f16(m.quant,
                           m.raw + static_cast<size_t>(expert) * m.stride_raw, dst, total,
                           device, stream);
            return;
        }
        else
            throw std::invalid_argument("dequant_matrix_to_f16: unsupported quant type " +
                                        std::to_string(m.quant));
        check_launch(cudaGetLastError(), "dequant_matrix_to_f16", device);
    }
} // namespace lajilao::models::cascade3::kernels
