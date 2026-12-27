// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- Q8_0 repack + packed GEMV ----------------
        // raw ggml Q8_0 block: fp16 d + int8 qs[32] (34 B).
        // packed layout: int8 q[N][K] then fp16 d[N][K/32].
        __global__ void repack_q8_0_kernel(const uint8_t *__restrict__ raw,
                                           int8_t *__restrict__ out_q,
                                           uint16_t *__restrict__ out_d, size_t nblocks,
                                           int blocks)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= nblocks)
                return;
            const int row = static_cast<int>(idx / static_cast<size_t>(blocks));
            const int b = static_cast<int>(idx % static_cast<size_t>(blocks));
            const uint8_t *blk = raw + idx * 34u;
            out_d[idx] = *reinterpret_cast<const uint16_t *>(blk);
            int8_t *dst = out_q + (static_cast<size_t>(row) * blocks + b) * 32u;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const uint32_t v = load_u32_unaligned2(blk + 2 + i * 4);
                *reinterpret_cast<uint32_t *>(dst + i * 4) = v;
            }
        }

        __global__ void repack_q8_0_slice_kernel(const uint8_t *__restrict__ raw,
                                                 int8_t *__restrict__ out_q,
                                                 uint16_t *__restrict__ out_d, size_t nblocks,
                                                 int kout_blocks, int src_blocks,
                                                 int src_block_start, int dst_row_offset)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= nblocks)
                return;
            const int row = static_cast<int>(idx / static_cast<size_t>(kout_blocks));
            const int b = static_cast<int>(idx % static_cast<size_t>(kout_blocks));
            const size_t src_idx =
                static_cast<size_t>(row) * static_cast<size_t>(src_blocks) + src_block_start + b;
            const uint8_t *blk = raw + src_idx * 34u;
            const size_t dst_block =
                static_cast<size_t>(dst_row_offset + row) * static_cast<size_t>(kout_blocks) + b;
            out_d[dst_block] = *reinterpret_cast<const uint16_t *>(blk);
            int8_t *dst = out_q + dst_block * 32u;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                *reinterpret_cast<uint32_t *>(dst + i * 4) =
                    load_u32_unaligned2(blk + 2 + i * 4);
        }

        __global__ void repack_q8_0_slice2_kernel(const uint8_t *__restrict__ raw,
                                                  int8_t *__restrict__ out_q,
                                                  uint16_t *__restrict__ out_d, size_t nblocks,
                                                  int kout_blocks, int src_blocks,
                                                  int src1, int src2, int bsplit,
                                                  int dst_row_offset)
        {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= nblocks)
                return;
            const int row = static_cast<int>(idx / static_cast<size_t>(kout_blocks));
            const int b = static_cast<int>(idx % static_cast<size_t>(kout_blocks));
            const int sb = b < bsplit ? (src1 + b) : (src2 + (b - bsplit));
            const size_t src_idx =
                static_cast<size_t>(row) * static_cast<size_t>(src_blocks) + sb;
            const uint8_t *blk = raw + src_idx * 34u;
            const size_t dst_block =
                static_cast<size_t>(dst_row_offset + row) * static_cast<size_t>(kout_blocks) + b;
            out_d[dst_block] = *reinterpret_cast<const uint16_t *>(blk);
            int8_t *dst = out_q + dst_block * 32u;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                *reinterpret_cast<uint32_t *>(dst + i * 4) =
                    load_u32_unaligned2(blk + 2 + i * 4);
        }

        __global__ void quantize_split_from_f32_kernel(const float *__restrict__ x,
                                                       int8_t *__restrict__ out_q,
                                                       uint16_t *__restrict__ out_d)
        {
            const int blk = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x) & 31;
            write_split_block_from_warp(x[blk * 32 + lane], lane, out_q + blk * 32, out_d + blk);
        }

    __global__ void quantize_f32_packed_q8_kernel(const float *__restrict__ src,
                                                   int8_t *__restrict__ out_q,
                                                   uint16_t *__restrict__ out_d, int K, int N)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nb = K >> 5;
        const int idx = static_cast<int>(blockIdx.x) * 8 + warp;
        if (idx >= N * nb)
            return;
        const int row = idx / nb;
        const int b = idx - row * nb;
        const float v = src[static_cast<size_t>(row) * K + b * 32 + lane];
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
        out_q[static_cast<size_t>(idx) * 32 + lane] = q;
        if (lane == 0)
            out_d[idx] = float_to_half_bits(d);
    }

        __global__ void quantize_bf16_packed_q8_kernel(const uint16_t *__restrict__ src,
                                                       int8_t *__restrict__ out_q,
                                                       uint16_t *__restrict__ out_d, int K,
                                                       int N)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int nb = K >> 5;
            const int idx = static_cast<int>(blockIdx.x) * 8 + warp;
            if (idx >= N * nb)
                return;
            const int row = idx / nb;
            const int b = idx - row * nb;
            const float v =
                bf16_bits_to_float(__ldg(src + static_cast<size_t>(row) * K + b * 32 + lane));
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
            out_q[static_cast<size_t>(idx) * 32 + lane] = q;
            if (lane == 0)
                out_d[idx] = float_to_half_bits(d);
        }

        __global__ void repack_q8_0_tc_kernel(const int8_t *__restrict__ src_q,
                                               const uint16_t *__restrict__ src_d,
                                               uint8_t *__restrict__ dst_tc, int K, int N)
        {
            const int nb = K >> 5;
            const int rt_count = (N + 15) >> 4;
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(rt_count) * nb * 136u;
            if (idx >= total)
                return;
            const size_t blk = idx / 136u;
            const int rem = static_cast<int>(idx - blk * 136u);
            const int rt = static_cast<int>(blk / nb);
            const int kb = static_cast<int>(blk - static_cast<size_t>(rt) * nb);
            uint8_t *out = dst_tc + blk * 544u;
            if (rem < 128)
            {
                const int region = rem >> 5;
                const int l = rem & 31;
                const int g = l >> 2;
                const int tig = l & 3;
                const int row = rt * 16 + g + ((region == 1 || region == 3) ? 8 : 0);
                uint32_t val = 0;
                if (row < N)
                {
                    const int8_t *p = src_q + static_cast<size_t>(row) * K +
                                      static_cast<size_t>(kb) * 32u + tig * 4 +
                                      ((region >= 2) ? 16 : 0);
                    val = *reinterpret_cast<const uint32_t *>(p);
                }
                *reinterpret_cast<uint32_t *>(out + rem * 4) = val;
            }
            else
            {
                const int g = rem - 128;
                const int r0 = rt * 16 + g;
                const int r1 = r0 + 8;
                const uint16_t d0 = (r0 < N) ? src_d[static_cast<size_t>(r0) * nb + kb] : 0;
                const uint16_t d1 = (r1 < N) ? src_d[static_cast<size_t>(r1) * nb + kb] : 0;
                *reinterpret_cast<uint32_t *>(out + 512 + g * 4) =
                    static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
            }
        }

    } // namespace

        __global__ void quantize_q8_to_q4k_kernel(const int8_t *__restrict__ src_q,
                                                  const uint16_t *__restrict__ src_d,
                                                  uint8_t *__restrict__ dst_q4, int K, int N)
        {
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int nwarps = static_cast<int>(blockDim.x) >> 5;
            const long long sb_idx = static_cast<long long>(blockIdx.x) * nwarps + warp;
            const int nsb = K >> 8;
            const long long total = static_cast<long long>(N) * static_cast<long long>(nsb);
            if (sb_idx >= total)
                return;
            const int row = static_cast<int>(sb_idx / nsb);
            const int sb = static_cast<int>(sb_idx - static_cast<long long>(row) * nsb);
            const int base_blk = sb * 8;
            const int8_t *qrow =
                src_q + static_cast<size_t>(row) * K + static_cast<size_t>(base_blk) * 32u;
            const uint16_t *drow =
                src_d + static_cast<size_t>(row) * (K / 32) + base_blk;
            float w[8], wmin[8], wmax[8], bneed[8], areq[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const float d = half_bits_to_float(drow[j]);
                w[j] = static_cast<float>(static_cast<int>(qrow[j * 32 + lane])) * d;
                float vmin = w[j];
                float vmax = w[j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                wmin[j] = vmin;
                wmax[j] = vmax;
            }
            float max_a = 0.0f;
            float max_b = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                bneed[j] = fmaxf(0.0f, -wmin[j]);
                areq[j] = (wmax[j] + bneed[j]) * (1.0f / 15.0f);
                max_a = fmaxf(max_a, areq[j]);
                max_b = fmaxf(max_b, bneed[j]);
            }
            const __half hd = __float2half(max_a > 0.0f ? max_a * (1.0f / 63.0f) : 0.0f);
            const __half hdm = __float2half(max_b > 0.0f ? max_b * (1.0f / 63.0f) : 0.0f);
            const float d = __half2float(hd);
            const float dmin = __half2float(hdm);
            uint8_t sc[8], mn[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int sv = 0, mv = 0;
                if (d > 0.0f)
                {
                    sv = static_cast<int>(ceilf(areq[j] / d));
                    if (sv < 1)
                        sv = 1;
                    if (sv > 63)
                        sv = 63;
                }
                if (dmin > 0.0f)
                {
                    mv = static_cast<int>(rintf(bneed[j] / dmin));
                    if (mv < 0)
                        mv = 0;
                    if (mv > 63)
                        mv = 63;
                }
                sc[j] = static_cast<uint8_t>(sv);
                mn[j] = static_cast<uint8_t>(mv);
            }
            uint8_t qv_arr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int qv = 0;
                if (d > 0.0f && sc[j] > 0)
                {
                    const float scale = d * static_cast<float>(sc[j]);
                    const float off = dmin * static_cast<float>(mn[j]);
                    qv = static_cast<int>(rintf((w[j] + off) / scale));
                    if (qv < 0)
                        qv = 0;
                    if (qv > 15)
                        qv = 15;
                }
                qv_arr[j] = static_cast<uint8_t>(qv);
            }
            uint8_t *ob = dst_q4 +
                          (static_cast<size_t>(row) * nsb + static_cast<size_t>(sb)) * 144u;
            if (lane == 0)
            {
                uint8_t scales[12];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    scales[i] = static_cast<uint8_t>((sc[i] & 63u) |
                                                     ((sc[i + 4] >> 4) << 6));
                    scales[4 + i] = static_cast<uint8_t>((mn[i] & 63u) |
                                                         ((mn[i + 4] >> 4) << 6));
                    scales[8 + i] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) |
                                                         ((mn[i + 4] & 0x0Fu) << 4));
                }
                const uint32_t w0 = static_cast<uint32_t>(__half_as_ushort(hd)) |
                                    (static_cast<uint32_t>(__half_as_ushort(hdm)) << 16);
                const uint32_t w1 = static_cast<uint32_t>(scales[0]) |
                                    (static_cast<uint32_t>(scales[1]) << 8) |
                                    (static_cast<uint32_t>(scales[2]) << 16) |
                                    (static_cast<uint32_t>(scales[3]) << 24);
                const uint32_t w2 = static_cast<uint32_t>(scales[4]) |
                                    (static_cast<uint32_t>(scales[5]) << 8) |
                                    (static_cast<uint32_t>(scales[6]) << 16) |
                                    (static_cast<uint32_t>(scales[7]) << 24);
                const uint32_t w3 = static_cast<uint32_t>(scales[8]) |
                                    (static_cast<uint32_t>(scales[9]) << 8) |
                                    (static_cast<uint32_t>(scales[10]) << 16) |
                                    (static_cast<uint32_t>(scales[11]) << 24);
                *reinterpret_cast<uint4 *>(ob) = make_uint4(w0, w1, w2, w3);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int qhi = __shfl_xor_sync(0xffffffffu, static_cast<int>(qv_arr[j]), 16);
                if (lane < 16)
                    ob[16 + j * 16 + lane] = static_cast<uint8_t>(
                        (qv_arr[j] & 0x0Fu) | ((static_cast<unsigned>(qhi) & 0x0Fu) << 4));
            }
        }

        __global__ void convert_q6k_to_q4k_kernel(const uint8_t *__restrict__ src_q6,
                                                  uint8_t *__restrict__ dst_q4, int K, int N)
        {
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int nwarps = static_cast<int>(blockDim.x) >> 5;
            const long long sb_idx = static_cast<long long>(blockIdx.x) * nwarps + warp;
            const int nsb = K >> 8;
            const long long total = static_cast<long long>(N) * static_cast<long long>(nsb);
            if (sb_idx >= total)
                return;
            const int row = static_cast<int>(sb_idx / nsb);
            const int sb = static_cast<int>(sb_idx - static_cast<long long>(row) * nsb);
            const uint8_t *blk = src_q6 +
                                 (static_cast<size_t>(row) * static_cast<size_t>(nsb) +
                                  static_cast<size_t>(sb)) * 210u;
            const float d6 =
                half_bits_to_float(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
            float w[8], wmin[8], wmax[8], bneed[8], areq[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int h = j >> 2;
                const int t = j & 3;
                const int ql_off = h * 64 + ((t & 1) ? 32 : 0);
                const int qh_off = 128 + h * 32;
                const int qlb = blk[ql_off + lane];
                const int qhb = blk[qh_off + lane];
                const int q = ((qlb >> ((t >= 2) ? 4 : 0)) & 0x0f) |
                              (((qhb >> (2 * t)) & 0x03) << 4);
                const int sc =
                    static_cast<int>(static_cast<int8_t>(blk[192 + h * 8 + 2 * t + (lane >= 16 ? 1 : 0)]));
                w[j] = d6 * static_cast<float>(sc) * static_cast<float>(q - 32);
                float vmin = w[j];
                float vmax = w[j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                wmin[j] = vmin;
                wmax[j] = vmax;
            }
            float max_a = 0.0f;
            float max_b = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                bneed[j] = fmaxf(0.0f, -wmin[j]);
                areq[j] = (wmax[j] + bneed[j]) * (1.0f / 15.0f);
                max_a = fmaxf(max_a, areq[j]);
                max_b = fmaxf(max_b, bneed[j]);
            }
            const __half hd = __float2half(max_a > 0.0f ? max_a * (1.0f / 63.0f) : 0.0f);
            const __half hdm = __float2half(max_b > 0.0f ? max_b * (1.0f / 63.0f) : 0.0f);
            const float d = __half2float(hd);
            const float dmin = __half2float(hdm);
            uint8_t sc[8], mn[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int sv = 0, mv = 0;
                if (d > 0.0f)
                {
                    sv = static_cast<int>(ceilf(areq[j] / d));
                    if (sv < 1)
                        sv = 1;
                    if (sv > 63)
                        sv = 63;
                }
                if (dmin > 0.0f)
                {
                    mv = static_cast<int>(rintf(bneed[j] / dmin));
                    if (mv < 0)
                        mv = 0;
                    if (mv > 63)
                        mv = 63;
                }
                sc[j] = static_cast<uint8_t>(sv);
                mn[j] = static_cast<uint8_t>(mv);
            }
            uint8_t qv_arr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int qv = 0;
                if (d > 0.0f && sc[j] > 0)
                {
                    const float scale = d * static_cast<float>(sc[j]);
                    const float off = dmin * static_cast<float>(mn[j]);
                    qv = static_cast<int>(rintf((w[j] + off) / scale));
                    if (qv < 0)
                        qv = 0;
                    if (qv > 15)
                        qv = 15;
                }
                qv_arr[j] = static_cast<uint8_t>(qv);
            }
            uint8_t *ob = dst_q4 +
                          (static_cast<size_t>(row) * static_cast<size_t>(nsb) +
                           static_cast<size_t>(sb)) * 144u;
            if (lane == 0)
            {
                uint8_t scales[12];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    scales[i] = static_cast<uint8_t>((sc[i] & 63u) |
                                                     ((sc[i + 4] >> 4) << 6));
                    scales[4 + i] = static_cast<uint8_t>((mn[i] & 63u) |
                                                         ((mn[i + 4] >> 4) << 6));
                    scales[8 + i] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) |
                                                         ((mn[i + 4] & 0x0Fu) << 4));
                }
                const uint32_t w0 = static_cast<uint32_t>(__half_as_ushort(hd)) |
                                    (static_cast<uint32_t>(__half_as_ushort(hdm)) << 16);
                const uint32_t w1 = static_cast<uint32_t>(scales[0]) |
                                    (static_cast<uint32_t>(scales[1]) << 8) |
                                    (static_cast<uint32_t>(scales[2]) << 16) |
                                    (static_cast<uint32_t>(scales[3]) << 24);
                const uint32_t w2 = static_cast<uint32_t>(scales[4]) |
                                    (static_cast<uint32_t>(scales[5]) << 8) |
                                    (static_cast<uint32_t>(scales[6]) << 16) |
                                    (static_cast<uint32_t>(scales[7]) << 24);
                const uint32_t w3 = static_cast<uint32_t>(scales[8]) |
                                    (static_cast<uint32_t>(scales[9]) << 8) |
                                    (static_cast<uint32_t>(scales[10]) << 16) |
                                    (static_cast<uint32_t>(scales[11]) << 24);
                *reinterpret_cast<uint4 *>(ob) = make_uint4(w0, w1, w2, w3);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int qhi =
                    __shfl_xor_sync(0xffffffffu, static_cast<int>(qv_arr[j]), 16);
                if (lane < 16)
                    ob[16 + j * 16 + lane] = static_cast<uint8_t>(
                        (qv_arr[j] & 0x0Fu) | ((static_cast<unsigned>(qhi) & 0x0Fu) << 4));
            }
        }

    void quantize_q8_1(const float *x, Q81 *out, int n, int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 32) != 0)
            throw std::invalid_argument("quantize_q8_1: n must be a positive multiple of 32");
        ::q4k_dp4a::quantize_f32_to_q8_1(x, out, n, device, stream);
    }

    void repack_q8_0(const void *raw, int8_t *out_q, uint16_t *out_d, int K, int N, int device,
                     cudaStream_t stream)
    {
        if (K <= 0 || (K % 32) != 0 || N <= 0)
            throw std::invalid_argument("repack_q8_0: invalid shape");
        const size_t nblocks = static_cast<size_t>(N) * static_cast<size_t>(K / 32);
        DeviceGuard guard(device, "repack_q8_0");
        const unsigned grid = static_cast<unsigned>((nblocks + 255) / 256);
        repack_q8_0_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), out_q, out_d, nblocks, K / 32);
        QWEN4_CHECK(cudaGetLastError(), "repack_q8_0 launch", device);
    }

    void repack_q8_0_slice(const void *raw, int8_t *out_q, uint16_t *out_d, int N_slice,
                           int K_out, int K_src, int src_block_start, int dst_row_offset,
                           int device, cudaStream_t stream)
    {
        if (N_slice <= 0 || K_out <= 0 || (K_out % 32) != 0 || K_src <= 0 ||
            (K_src % 32) != 0 || src_block_start < 0 ||
            src_block_start + K_out / 32 > K_src / 32)
            throw std::invalid_argument("repack_q8_0_slice: invalid shape");
        const int kb = K_out / 32;
        const int sb = K_src / 32;
        const size_t nblocks = static_cast<size_t>(N_slice) * static_cast<size_t>(kb);
        DeviceGuard guard(device, "repack_q8_0_slice");
        repack_q8_0_slice_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint8_t *>(raw), out_q, out_d, nblocks, kb, sb, src_block_start,
            dst_row_offset);
        QWEN4_CHECK(cudaGetLastError(), "repack_q8_0_slice launch", device);
    }

    void repack_q8_0_slice2(const void *raw, int8_t *out_q, uint16_t *out_d, int N_slice,
                            int K_out, int K_src, int src1, int src2, int bsplit,
                            int dst_row_offset, int device, cudaStream_t stream)
    {
        if (N_slice <= 0 || K_out <= 0 || (K_out % 32) != 0 || K_src <= 0 ||
            (K_src % 32) != 0 || src1 < 0 || src2 < 0 || bsplit < 0 || bsplit > K_out / 32 ||
            src1 + bsplit > K_src / 32 || src2 + (K_out / 32 - bsplit) > K_src / 32)
            throw std::invalid_argument("repack_q8_0_slice2: invalid shape");
        const int kb = K_out / 32;
        const int sb = K_src / 32;
        const size_t nblocks = static_cast<size_t>(N_slice) * static_cast<size_t>(kb);
        DeviceGuard guard(device, "repack_q8_0_slice2");
        repack_q8_0_slice2_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0,
                                    stream>>>(static_cast<const uint8_t *>(raw), out_q, out_d,
                                              nblocks, kb, sb, src1, src2, bsplit,
                                              dst_row_offset);
        QWEN4_CHECK(cudaGetLastError(), "repack_q8_0_slice2 launch", device);
    }

    void quantize_split_from_f32(const float *x, int8_t *out_q, uint16_t *out_d, int n,
                                 int device, cudaStream_t stream)
    {
        if (n <= 0 || (n % 256) != 0)
            throw std::invalid_argument("quantize_split_from_f32: n must be a multiple of 256");
        const int blocks = n / 32;
        DeviceGuard guard(device, "quantize_split_from_f32");
        quantize_split_from_f32_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(x, out_q, out_d);
        QWEN4_CHECK(cudaGetLastError(), "quantize_split_from_f32 launch", device);
    }

    void quantize_f32_q8_0_packed(const float *src, int8_t *out_q, uint16_t *out_d, int K, int N,
                                  int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "quantize_f32_q8_0_packed");
        const int warps = N * (K / 32);
        quantize_f32_packed_q8_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(src, out_q, out_d, K,
                                                                            N);
        QWEN4_CHECK(cudaGetLastError(), "quantize_f32_q8_0_packed launch", device);
    }

    void quantize_bf16_q8_0_packed(const uint16_t *src, int8_t *out_q, uint16_t *out_d, int K,
                                   int N, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "quantize_bf16_q8_0_packed");
        const int warps = N * (K / 32);
        quantize_bf16_packed_q8_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(src, out_q, out_d,
                                                                             K, N);
        QWEN4_CHECK(cudaGetLastError(), "quantize_bf16_q8_0_packed launch", device);
    }

    void convert_q6k_to_q4k(const void *src_q6, uint8_t *dst_q4, int K, int N, int device,
                             cudaStream_t stream)
    {
        if (K <= 0 || (K % 256) != 0 || N <= 0)
            throw std::invalid_argument("convert_q6k_to_q4k: invalid shape");
        DeviceGuard guard(device, "convert_q6k_to_q4k");
        const long long total = static_cast<long long>(N) *
                                static_cast<long long>(K / 256);
        const int warps = 8;
        const long long grid = (total + warps - 1) / warps;
        convert_q6k_to_q4k_kernel<<<static_cast<unsigned>(grid), warps * 32, 0, stream>>>(
            static_cast<const uint8_t *>(src_q6), dst_q4, K, N);
        QWEN4_CHECK(cudaGetLastError(), "convert_q6k_to_q4k launch", device);
    }

    void repack_q8_0_tc_layout(const int8_t *src_q, const uint16_t *src_d, uint8_t *dst_tc,
                               int K, int N, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "repack_q8_0_tc_layout");
        const int nb = K >> 5;
        const int rt_count = (N + 15) >> 4;
        const size_t total = static_cast<size_t>(rt_count) * nb * 136u;
        repack_q8_0_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src_q, src_d, dst_tc, K,
                                                                      N);
        QWEN4_CHECK(cudaGetLastError(), "repack_q8_0_tc_layout launch", device);
    }


    void quantize_q8_to_q4k(const int8_t *src_q, const uint16_t *src_d, uint8_t *dst_q4,
                            int K, int N, int device, cudaStream_t stream)
    {
        if (K <= 0 || N <= 0 || (K % 256) != 0)
            throw std::invalid_argument("quantize_q8_to_q4k: invalid shape");
        DeviceGuard guard(device, "quantize_q8_to_q4k");
        const long long total = static_cast<long long>(N) * static_cast<long long>(K / 256);
        const int warps = 8;
        const long long grid = (total + warps - 1) / warps;
        quantize_q8_to_q4k_kernel<<<static_cast<unsigned>(grid), warps * 32, 0, stream>>>(
            src_q, src_d, dst_q4, K, N);
        QWEN4_CHECK(cudaGetLastError(), "quantize_q8_to_q4k launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
