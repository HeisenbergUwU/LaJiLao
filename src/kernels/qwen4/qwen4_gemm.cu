// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_kernels_common.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // Tiled Q8_0 x split-Q8 prefill GEMM: 64 tokens x 64 rows, 64 K per barrier.
        __global__ void __launch_bounds__(256) gemm_q8_0_tiled_kernel(
            const int8_t *__restrict__ wq, const uint16_t *__restrict__ wd,
            const int8_t *__restrict__ xq, const uint16_t *__restrict__ xd,
            float *__restrict__ y, int K, int N, int T, int split_k)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int bn = static_cast<int>(blockIdx.x) * 64;
            const int bm = static_cast<int>(blockIdx.y) * 64;
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid & 15;
            const int ty = tid >> 4;
            const int nsub = K >> 5;
            const int r_load = tid >> 2;
            const int seg = tid & 3;
            __shared__ int32_t sX[64][17];
            __shared__ int32_t sW[64][17];
            __shared__ float sXs[64][2];
            __shared__ float sWs[64][2];
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = 0.0f;
            const int m_row = bm + r_load;
            const int n_row = bn + r_load;
            const int nsub_per = nsub / split_k;
            const int sub_begin = static_cast<int>(blockIdx.z) * nsub_per;
            const int sub_end = sub_begin + nsub_per;
            float *ybase =
                (split_k == 1) ? y : y + static_cast<size_t>(blockIdx.z) * T * N;
            for (int sub = sub_begin; sub < sub_end; sub += 2)
            {
                if (m_row < T)
                {
                    const int32_t *xp = reinterpret_cast<const int32_t *>(
                        xq + static_cast<size_t>(m_row) * K + static_cast<size_t>(sub) * 32u +
                        seg * 16u);
                    const int4 v = *reinterpret_cast<const int4 *>(xp);
                    sX[r_load][seg * 4 + 0] = v.x;
                    sX[r_load][seg * 4 + 1] = v.y;
                    sX[r_load][seg * 4 + 2] = v.z;
                    sX[r_load][seg * 4 + 3] = v.w;
                    if (seg == 0)
                    {
                        sXs[r_load][0] =
                            half_bits_to_float(xd[static_cast<size_t>(m_row) * nsub + sub]);
                        sXs[r_load][1] =
                            half_bits_to_float(xd[static_cast<size_t>(m_row) * nsub + sub + 1]);
                    }
                }
                else
                {
                    sX[r_load][seg * 4 + 0] = 0;
                    sX[r_load][seg * 4 + 1] = 0;
                    sX[r_load][seg * 4 + 2] = 0;
                    sX[r_load][seg * 4 + 3] = 0;
                    if (seg == 0)
                    {
                        sXs[r_load][0] = 0.0f;
                        sXs[r_load][1] = 0.0f;
                    }
                }
                if (n_row < N)
                {
                    const int32_t *wp = reinterpret_cast<const int32_t *>(
                        wq + static_cast<size_t>(n_row) * K + static_cast<size_t>(sub) * 32u +
                        seg * 16u);
                    const int4 v = *reinterpret_cast<const int4 *>(wp);
                    sW[r_load][seg * 4 + 0] = v.x;
                    sW[r_load][seg * 4 + 1] = v.y;
                    sW[r_load][seg * 4 + 2] = v.z;
                    sW[r_load][seg * 4 + 3] = v.w;
                    if (seg == 0)
                    {
                        sWs[r_load][0] =
                            half_bits_to_float(wd[static_cast<size_t>(n_row) * nsub + sub]);
                        sWs[r_load][1] =
                            half_bits_to_float(wd[static_cast<size_t>(n_row) * nsub + sub + 1]);
                    }
                }
                else
                {
                    sW[r_load][seg * 4 + 0] = 0;
                    sW[r_load][seg * 4 + 1] = 0;
                    sW[r_load][seg * 4 + 2] = 0;
                    sW[r_load][seg * 4 + 3] = 0;
                    if (seg == 0)
                    {
                        sWs[r_load][0] = 0.0f;
                        sWs[r_load][1] = 0.0f;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 2; ++p)
                {
                    int32_t ia[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4)
                    {
                        const int col = p * 8 + k4;
                        const int32_t a0 = sX[ty * 4 + 0][col];
                        const int32_t a1 = sX[ty * 4 + 1][col];
                        const int32_t a2 = sX[ty * 4 + 2][col];
                        const int32_t a3 = sX[ty * 4 + 3][col];
                        const int32_t b0 = sW[tx * 4 + 0][col];
                        const int32_t b1 = sW[tx * 4 + 1][col];
                        const int32_t b2 = sW[tx * 4 + 2][col];
                        const int32_t b3 = sW[tx * 4 + 3][col];
                        ia[0][0] = __dp4a(a0, b0, ia[0][0]);
                        ia[0][1] = __dp4a(a0, b1, ia[0][1]);
                        ia[0][2] = __dp4a(a0, b2, ia[0][2]);
                        ia[0][3] = __dp4a(a0, b3, ia[0][3]);
                        ia[1][0] = __dp4a(a1, b0, ia[1][0]);
                        ia[1][1] = __dp4a(a1, b1, ia[1][1]);
                        ia[1][2] = __dp4a(a1, b2, ia[1][2]);
                        ia[1][3] = __dp4a(a1, b3, ia[1][3]);
                        ia[2][0] = __dp4a(a2, b0, ia[2][0]);
                        ia[2][1] = __dp4a(a2, b1, ia[2][1]);
                        ia[2][2] = __dp4a(a2, b2, ia[2][2]);
                        ia[2][3] = __dp4a(a2, b3, ia[2][3]);
                        ia[3][0] = __dp4a(a3, b0, ia[3][0]);
                        ia[3][1] = __dp4a(a3, b1, ia[3][1]);
                        ia[3][2] = __dp4a(a3, b2, ia[3][2]);
                        ia[3][3] = __dp4a(a3, b3, ia[3][3]);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const float xs = sXs[ty * 4 + i][p];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] +=
                                static_cast<float>(ia[i][j]) * xs * sWs[tx * 4 + j][p];
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int m = bm + ty * 4 + i;
                if (m >= T)
                    continue;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = bn + tx * 4 + j;
                    if (n < N)
                        ybase[static_cast<size_t>(m) * N + n] = acc[i][j];
                }
            }
#else
            (void)wq; (void)wd; (void)xq; (void)xd; (void)y; (void)K; (void)N; (void)T; (void)split_k;
#endif
        }

        // Q8_0 x split-Q8 prefill GEMM on Turing INT8 Tensor Cores (packed TC weight layout).
        // 128 output rows x 64 tokens per CTA; each of 8 warps handles 16 rows x 64 tokens.
        template <bool SPLIT, int WARPS = 8>
        __global__ void __launch_bounds__(WARPS * 32) gemm_q8_0_tc_kernel(
            const uint8_t *__restrict__ wtc, const int8_t *__restrict__ xq,
            const uint16_t *__restrict__ xd, float *__restrict__ y, int K, int N, int T,
            int split_k, float *__restrict__ scratch)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int rt = static_cast<int>(blockIdx.y) * WARPS + warp;
            const int rt_count = (N + 15) >> 4;
            const int n0 = static_cast<int>(blockIdx.x) * 64;
            if (n0 >= T || static_cast<int>(blockIdx.y) * WARPS >= rt_count)
                return;
            const bool active_row = rt < rt_count;
            const int r0 = rt * 16 + g;
            const int r1 = r0 + 8;
            const bool v0 = active_row && r0 < N;
            const bool v1 = active_row && r1 < N;
            const int nb32 = K >> 5;
            int k_begin = 0;
            int k_end = nb32;
            int split_id = 0;
            if constexpr (SPLIT)
            {
                split_id = static_cast<int>(blockIdx.z);
                const int nb256 = nb32 >> 3;
                const int per = nb256 / split_k;
                k_begin = split_id * per * 8;
                k_end = (split_id + 1) * per * 8;
            }
            __shared__ __align__(16) int8_t s_xq[64 * 256];
            __shared__ __align__(16) uint16_t s_dx[8 * 64];
            float acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[nt][j] = 0.0f;
            for (int k0 = k_begin; k0 < k_end; k0 += 8)
            {
                const int nb_here = min(8, nb32 - k0);
                for (int idx = tid; idx < 64 * 8; idx += WARPS * 32)
                {
                    const int t_loc = idx >> 3;
                    const int b = idx & 7;
                    const int t_glob = n0 + t_loc;
                    const int bs = (b + t_loc) & 7;
                    uint4 *dst = reinterpret_cast<uint4 *>(s_xq + (t_loc * 8 + bs) * 32);
                    if (t_glob < T && b < nb_here)
                    {
                        const int8_t *src =
                            xq + static_cast<size_t>(t_glob) * K +
                            static_cast<size_t>(k0 + b) * 32u;
                        const uint4 a = *reinterpret_cast<const uint4 *>(src);
                        const uint4 c = *reinterpret_cast<const uint4 *>(src + 16);
                        const int sw = ((b >> 2) & 1) << 4;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(dst);
                        *reinterpret_cast<uint4 *>(cb + sw) =
                            make_uint4(a.x, c.x, a.y, c.y);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(a.z, c.z, a.w, c.w);
                        const int nt_loc = t_loc >> 3;
                        const int rem = t_loc & 7;
                        const int dsws = ((rem >> 1) * 8 + nt_loc) ^ ((b & 7) << 1);
                        s_dx[b * 64 + dsws * 2 + (rem & 1)] =
                            xd[static_cast<size_t>(t_glob) * nb32 + k0 + b];
                    }
                    else
                    {
                        const int sw = ((b >> 2) & 1) << 4;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(dst);
                        *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(0, 0, 0, 0);
                        const int nt_loc = t_loc >> 3;
                        const int rem = t_loc & 7;
                        const int dsws = ((rem >> 1) * 8 + nt_loc) ^ ((b & 7) << 1);
                        s_dx[b * 64 + dsws * 2 + (rem & 1)] = 0;
                    }
                }
                __syncthreads();
                if (active_row)
                {
                    const int8_t *my_xq = s_xq;
#pragma unroll 2
                    for (int b = 0; b < nb_here; ++b)
                    {
                        const uint8_t *wblk =
                            wtc + (static_cast<size_t>(rt) * nb32 + (k0 + b)) * 544u;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(wblk + lane * 4);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(wblk + 128 + lane * 4);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(wblk + 256 + lane * 4);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(wblk + 384 + lane * 4);
                        const uint32_t ds_pair =
                            *reinterpret_cast<const uint32_t *>(wblk + 512 + g * 4);
                        const float dw0 = v0 ? half_bits_to_float(static_cast<uint16_t>(ds_pair & 0xffffu)) : 0.0f;
                        const float dw1 = v1 ? half_bits_to_float(static_cast<uint16_t>(ds_pair >> 16)) : 0.0f;
                        const int bsw = (b + g) & 7;
                        const int xoff = (tig * 8) ^ (((b >> 2) & 1) << 4);
                        const int8_t *xbase = my_xq + g * 256 + bsw * 32 + xoff;
#pragma unroll
                        for (int nt = 0; nt < 8; nt += 2)
                        {
                            const int dsw = (tig * 8 + nt) ^ ((b & 7) << 1);
                            const uint2 dh = *reinterpret_cast<const uint2 *>(
                                &s_dx[b * 64 + dsw * 2]);
                            {
                                const uint2 xv =
                                    *reinterpret_cast<const uint2 *>(xbase + nt * 8 * 256);
                                int32_t d[4] = {0, 0, 0, 0};
                                mma_s8_m16n8k32(d, a0, a1, a2, a3, xv.x, xv.y);
                                const float2 dx =
                                    __half22float2(*reinterpret_cast<const __half2 *>(&dh.x));
                                acc[nt][0] =
                                    fmaf(dw0 * dx.x, static_cast<float>(d[0]), acc[nt][0]);
                                acc[nt][1] =
                                    fmaf(dw0 * dx.y, static_cast<float>(d[1]), acc[nt][1]);
                                acc[nt][2] =
                                    fmaf(dw1 * dx.x, static_cast<float>(d[2]), acc[nt][2]);
                                acc[nt][3] =
                                    fmaf(dw1 * dx.y, static_cast<float>(d[3]), acc[nt][3]);
                            }
                            {
                                const uint2 xv = *reinterpret_cast<const uint2 *>(
                                    xbase + (nt + 1) * 8 * 256);
                                int32_t d[4] = {0, 0, 0, 0};
                                mma_s8_m16n8k32(d, a0, a1, a2, a3, xv.x, xv.y);
                                const float2 dx =
                                    __half22float2(*reinterpret_cast<const __half2 *>(&dh.y));
                                acc[nt + 1][0] =
                                    fmaf(dw0 * dx.x, static_cast<float>(d[0]), acc[nt + 1][0]);
                                acc[nt + 1][1] =
                                    fmaf(dw0 * dx.y, static_cast<float>(d[1]), acc[nt + 1][1]);
                                acc[nt + 1][2] =
                                    fmaf(dw1 * dx.x, static_cast<float>(d[2]), acc[nt + 1][2]);
                                acc[nt + 1][3] =
                                    fmaf(dw1 * dx.y, static_cast<float>(d[3]), acc[nt + 1][3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            if (active_row)
            {
                float *out = y;
                if constexpr (SPLIT)
                    out = scratch + static_cast<size_t>(split_id) * static_cast<size_t>(T) *
                                      static_cast<size_t>(N);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    const int t0 = n0 + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (v0)
                    {
                        if (t0 < T)
                            out[static_cast<size_t>(t0) * N + r0] = acc[nt][0];
                        if (t1 < T)
                            out[static_cast<size_t>(t1) * N + r0] = acc[nt][1];
                    }
                    if (v1)
                    {
                        if (t0 < T)
                            out[static_cast<size_t>(t0) * N + r1] = acc[nt][2];
                        if (t1 < T)
                            out[static_cast<size_t>(t1) * N + r1] = acc[nt][3];
                    }
                }
            }
#else
            (void)wtc; (void)xq; (void)xd; (void)y; (void)K; (void)N; (void)T;
            (void)split_k; (void)scratch;
#endif
        }

        template <bool SPLIT, int WARPS = 8>
        __global__ void __launch_bounds__(WARPS * 32, 2) gemm_q8_0_tc_dbl_kernel(
            const uint8_t *__restrict__ wtc, const int8_t *__restrict__ xq,
            const uint16_t *__restrict__ xd, float *__restrict__ y, int K, int N, int T,
            int split_k, float *__restrict__ scratch)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int rt_count = (N + 15) >> 4;
            const int rt0 = (static_cast<int>(blockIdx.y) * WARPS + warp) * 2;
            const int rt1 = rt0 + 1;
            const int n0 = static_cast<int>(blockIdx.x) * 64;
            if (n0 >= T || static_cast<int>(blockIdx.y) * WARPS * 2 >= rt_count)
                return;
            const bool active0 = rt0 < rt_count;
            const bool active1 = rt1 < rt_count;
            const int r00 = rt0 * 16 + g;
            const int r01 = r00 + 8;
            const int r10 = rt1 * 16 + g;
            const int r11 = r10 + 8;
            const bool v00 = active0 && r00 < N;
            const bool v01 = active0 && r01 < N;
            const bool v10 = active1 && r10 < N;
            const bool v11 = active1 && r11 < N;
            const int nb32 = K >> 5;
            int k_begin = 0, k_end = nb32, split_id = 0;
            if constexpr (SPLIT)
            {
                split_id = static_cast<int>(blockIdx.z);
                const int nb256 = nb32 >> 3;
                const int per = nb256 / split_k;
                k_begin = split_id * per * 8;
                k_end = (split_id + 1) * per * 8;
            }
            __shared__ __align__(16) int8_t s_xq[64 * 256];
            __shared__ __align__(16) uint16_t s_dx[8 * 64];
            float acc0[8][4], acc1[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    acc0[nt][j] = 0.0f;
                    acc1[nt][j] = 0.0f;
                }
            for (int k0 = k_begin; k0 < k_end; k0 += 8)
            {
                const int nb_here = min(8, nb32 - k0);
                for (int idx = tid; idx < 64 * 8; idx += WARPS * 32)
                {
                    const int t_loc = idx >> 3;
                    const int b = idx & 7;
                    const int t_glob = n0 + t_loc;
                    const int bs = (b + t_loc) & 7;
                    uint4 *dst = reinterpret_cast<uint4 *>(s_xq + (t_loc * 8 + bs) * 32);
                    if (t_glob < T && b < nb_here)
                    {
                        const int8_t *src =
                            xq + static_cast<size_t>(t_glob) * K +
                            static_cast<size_t>(k0 + b) * 32u;
                        const uint4 a = *reinterpret_cast<const uint4 *>(src);
                        const uint4 c = *reinterpret_cast<const uint4 *>(src + 16);
                        const int sw = ((b >> 2) & 1) << 4;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(dst);
                        *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(a.x, c.x, a.y, c.y);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(a.z, c.z, a.w, c.w);
                        const int nt_loc = t_loc >> 3;
                        const int rem = t_loc & 7;
                        const int dsws = ((rem >> 1) * 8 + nt_loc) ^ ((b & 7) << 1);
                        s_dx[b * 64 + dsws * 2 + (rem & 1)] =
                            xd[static_cast<size_t>(t_glob) * nb32 + k0 + b];
                    }
                    else
                    {
                        const int sw = ((b >> 2) & 1) << 4;
                        uint8_t *cb = reinterpret_cast<uint8_t *>(dst);
                        *reinterpret_cast<uint4 *>(cb + sw) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4 *>(cb + (sw ^ 16)) =
                            make_uint4(0, 0, 0, 0);
                        const int nt_loc = t_loc >> 3;
                        const int rem = t_loc & 7;
                        const int dsws = ((rem >> 1) * 8 + nt_loc) ^ ((b & 7) << 1);
                        s_dx[b * 64 + dsws * 2 + (rem & 1)] = 0;
                    }
                }
                __syncthreads();
                {
                    const int8_t *my_xq = s_xq;
#pragma unroll 2
                    for (int b = 0; b < nb_here; ++b)
                    {
                        const uint8_t *wblk0 =
                            wtc + (static_cast<size_t>(rt0) * nb32 + (k0 + b)) * 544u;
                        const uint8_t *wblk1 =
                            wtc + (static_cast<size_t>(rt1) * nb32 + (k0 + b)) * 544u;
                        uint32_t a00=0,a01=0,a02=0,a03=0,ds0=0;
                        uint32_t a10=0,a11=0,a12=0,a13=0,ds1=0;
                        if (active0)
                        {
                            a00 = *reinterpret_cast<const uint32_t *>(wblk0 + lane * 4);
                            a01 = *reinterpret_cast<const uint32_t *>(wblk0 + 128 + lane * 4);
                            a02 = *reinterpret_cast<const uint32_t *>(wblk0 + 256 + lane * 4);
                            a03 = *reinterpret_cast<const uint32_t *>(wblk0 + 384 + lane * 4);
                            ds0 = *reinterpret_cast<const uint32_t *>(wblk0 + 512 + g * 4);
                        }
                        if (active1)
                        {
                            a10 = *reinterpret_cast<const uint32_t *>(wblk1 + lane * 4);
                            a11 = *reinterpret_cast<const uint32_t *>(wblk1 + 128 + lane * 4);
                            a12 = *reinterpret_cast<const uint32_t *>(wblk1 + 256 + lane * 4);
                            a13 = *reinterpret_cast<const uint32_t *>(wblk1 + 384 + lane * 4);
                            ds1 = *reinterpret_cast<const uint32_t *>(wblk1 + 512 + g * 4);
                        }
                        const float dw00 = v00 ? half_bits_to_float(static_cast<uint16_t>(ds0 & 0xffffu)) : 0.0f;
                        const float dw01 = v01 ? half_bits_to_float(static_cast<uint16_t>(ds0 >> 16)) : 0.0f;
                        const float dw10 = v10 ? half_bits_to_float(static_cast<uint16_t>(ds1 & 0xffffu)) : 0.0f;
                        const float dw11 = v11 ? half_bits_to_float(static_cast<uint16_t>(ds1 >> 16)) : 0.0f;
                        const int bsw = (b + g) & 7;
                        const int xoff = (tig * 8) ^ (((b >> 2) & 1) << 4);
                        const int8_t *xbase = my_xq + g * 256 + bsw * 32 + xoff;
#pragma unroll
                        for (int nt = 0; nt < 8; nt += 2)
                        {
                            const int dsw = (tig * 8 + nt) ^ ((b & 7) << 1);
                            const uint2 dh = *reinterpret_cast<const uint2 *>(&s_dx[b * 64 + dsw * 2]);
                            {
                                const uint2 xv = *reinterpret_cast<const uint2 *>(xbase + nt * 8 * 256);
                                int32_t d0[4]={0,0,0,0}, d1[4]={0,0,0,0};
                                mma_s8_m16n8k32(d0,a00,a01,a02,a03,xv.x,xv.y);
                                mma_s8_m16n8k32(d1,a10,a11,a12,a13,xv.x,xv.y);
                                const float2 dx = __half22float2(*reinterpret_cast<const __half2 *>(&dh.x));
                                acc0[nt][0]=fmaf(dw00*dx.x,static_cast<float>(d0[0]),acc0[nt][0]);
                                acc0[nt][1]=fmaf(dw00*dx.y,static_cast<float>(d0[1]),acc0[nt][1]);
                                acc0[nt][2]=fmaf(dw01*dx.x,static_cast<float>(d0[2]),acc0[nt][2]);
                                acc0[nt][3]=fmaf(dw01*dx.y,static_cast<float>(d0[3]),acc0[nt][3]);
                                acc1[nt][0]=fmaf(dw10*dx.x,static_cast<float>(d1[0]),acc1[nt][0]);
                                acc1[nt][1]=fmaf(dw10*dx.y,static_cast<float>(d1[1]),acc1[nt][1]);
                                acc1[nt][2]=fmaf(dw11*dx.x,static_cast<float>(d1[2]),acc1[nt][2]);
                                acc1[nt][3]=fmaf(dw11*dx.y,static_cast<float>(d1[3]),acc1[nt][3]);
                            }
                            {
                                const uint2 xv = *reinterpret_cast<const uint2 *>(xbase + (nt+1) * 8 * 256);
                                int32_t d0[4]={0,0,0,0}, d1[4]={0,0,0,0};
                                mma_s8_m16n8k32(d0,a00,a01,a02,a03,xv.x,xv.y);
                                mma_s8_m16n8k32(d1,a10,a11,a12,a13,xv.x,xv.y);
                                const float2 dx = __half22float2(*reinterpret_cast<const __half2 *>(&dh.y));
                                acc0[nt+1][0]=fmaf(dw00*dx.x,static_cast<float>(d0[0]),acc0[nt+1][0]);
                                acc0[nt+1][1]=fmaf(dw00*dx.y,static_cast<float>(d0[1]),acc0[nt+1][1]);
                                acc0[nt+1][2]=fmaf(dw01*dx.x,static_cast<float>(d0[2]),acc0[nt+1][2]);
                                acc0[nt+1][3]=fmaf(dw01*dx.y,static_cast<float>(d0[3]),acc0[nt+1][3]);
                                acc1[nt+1][0]=fmaf(dw10*dx.x,static_cast<float>(d1[0]),acc1[nt+1][0]);
                                acc1[nt+1][1]=fmaf(dw10*dx.y,static_cast<float>(d1[1]),acc1[nt+1][1]);
                                acc1[nt+1][2]=fmaf(dw11*dx.x,static_cast<float>(d1[2]),acc1[nt+1][2]);
                                acc1[nt+1][3]=fmaf(dw11*dx.y,static_cast<float>(d1[3]),acc1[nt+1][3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            {
                float *out = y;
                if constexpr (SPLIT)
                    out = scratch + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                {
                    const int t0 = n0 + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (v00) { if(t0<T) out[static_cast<size_t>(t0)*N+r00]=acc0[nt][0]; if(t1<T) out[static_cast<size_t>(t1)*N+r00]=acc0[nt][1]; }
                    if (v01) { if(t0<T) out[static_cast<size_t>(t0)*N+r01]=acc0[nt][2]; if(t1<T) out[static_cast<size_t>(t1)*N+r01]=acc0[nt][3]; }
                    if (v10) { if(t0<T) out[static_cast<size_t>(t0)*N+r10]=acc1[nt][0]; if(t1<T) out[static_cast<size_t>(t1)*N+r10]=acc1[nt][1]; }
                    if (v11) { if(t0<T) out[static_cast<size_t>(t0)*N+r11]=acc1[nt][2]; if(t1<T) out[static_cast<size_t>(t1)*N+r11]=acc1[nt][3]; }
                }
            }
#else
            (void)wtc; (void)xq; (void)xd; (void)y; (void)K; (void)N; (void)T;
            (void)split_k; (void)scratch;
#endif
        }


        // ---------------- Batched BF16 GEMM (FP16 Tensor Core) ----------------
        __global__ void __launch_bounds__(128) gemm_bf16_tiled_kernel(
            const uint16_t *__restrict__ w, const float *__restrict__ x,
            float *__restrict__ y, int K, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            namespace wmma = nvcuda::wmma;
            const int n0 = static_cast<int>(blockIdx.x) * 64;
            const int m0 = static_cast<int>(blockIdx.y) * 64;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int wm = (warp >> 1) * 32;
            const int wn = (warp & 1) * 32;
            __shared__ __align__(32) union
            {
                struct
                {
                    __half sA[64][32];
                    __half sW[64][32];
                } ab;
                float sC[64][64];
            } smem;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::fill_fragment(acc[i][j], 0.0f);
            for (int k0 = 0; k0 < K; k0 += 32)
            {
                for (int idx = tid; idx < 64 * 8; idx += 128)
                {
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int m = m0 + r;
                    __half *dst = &smem.ab.sA[r][seg * 4];
                    if (m < T)
                    {
                        const float4 v = *reinterpret_cast<const float4 *>(
                            x + static_cast<size_t>(m) * K + k0 + seg * 4);
                        const __half2 h01 = __floats2half2_rn(v.x, v.y);
                        const __half2 h23 = __floats2half2_rn(v.z, v.w);
                        *reinterpret_cast<uint2 *>(dst) =
                            make_uint2(*reinterpret_cast<const unsigned *>(&h01),
                                       *reinterpret_cast<const unsigned *>(&h23));
                    }
                    else
                    {
                        *reinterpret_cast<uint2 *>(dst) = make_uint2(0u, 0u);
                    }
                }
                for (int idx = tid; idx < 64 * 8; idx += 128)
                {
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int n = n0 + r;
                    __half *dst = &smem.ab.sW[r][seg * 4];
                    if (n < N)
                    {
                        const uint2 raw = *reinterpret_cast<const uint2 *>(
                            w + static_cast<size_t>(n) * K + k0 + seg * 4);
                        const float w0 = bf16_bits_to_float(static_cast<uint16_t>(raw.x & 0xffffu));
                        const float w1 = bf16_bits_to_float(static_cast<uint16_t>(raw.x >> 16));
                        const float w2 = bf16_bits_to_float(static_cast<uint16_t>(raw.y & 0xffffu));
                        const float w3 = bf16_bits_to_float(static_cast<uint16_t>(raw.y >> 16));
                        const __half2 h01 = __floats2half2_rn(w0, w1);
                        const __half2 h23 = __floats2half2_rn(w2, w3);
                        *reinterpret_cast<uint2 *>(dst) =
                            make_uint2(*reinterpret_cast<const unsigned *>(&h01),
                                       *reinterpret_cast<const unsigned *>(&h23));
                    }
                    else
                    {
                        *reinterpret_cast<uint2 *>(dst) = make_uint2(0u, 0u);
                    }
                }
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        wmma::load_matrix_sync(a[i], &smem.ab.sA[wm + i * 16][kk], 32);
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        wmma::load_matrix_sync(b[j], &smem.ab.sW[wn + j * 16][kk], 32);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                            wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::store_matrix_sync(&smem.sC[(wm + i * 16)][(wn + j * 16)],
                                            acc[i][j], 64, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 64 * 16; idx += 128)
            {
                const int r = idx >> 4;
                const int seg = idx & 15;
                const int m = m0 + r;
                if (m >= T)
                    continue;
                const int ncol = n0 + seg * 4;
                if (ncol + 3 < N)
                {
                    *reinterpret_cast<float4 *>(y + static_cast<size_t>(m) * N + ncol) =
                        *reinterpret_cast<const float4 *>(&smem.sC[r][seg * 4]);
                }
                else
                {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        const int n = ncol + q;
                        if (n < N)
                            y[static_cast<size_t>(m) * N + n] = smem.sC[r][seg * 4 + q];
                    }
                }
            }
#else
            (void)w; (void)x; (void)y; (void)K; (void)N; (void)T;
#endif
        }

        template <int BM>
        __global__ void gemm_bf16_batch_kernel(const uint16_t *__restrict__ w,
                                               const float *__restrict__ x,
                                               float *__restrict__ y, int K, int N, int T)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;
            const int tbase = static_cast<int>(blockIdx.y) * BM;
            const int tcnt = min(BM, T - tbase);
            if (tcnt <= 0)
                return;
            const uint16_t *wrow = w + static_cast<size_t>(row) * K;
            float acc[BM];
#pragma unroll
            for (int t = 0; t < BM; ++t)
                acc[t] = 0.0f;
            for (int k = lane * 8; k < K; k += 256)
            {
                const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + k);
                const float w0 = bf16_bits_to_float(static_cast<uint16_t>(wv.x & 0xffffu));
                const float w1 = bf16_bits_to_float(static_cast<uint16_t>(wv.x >> 16));
                const float w2 = bf16_bits_to_float(static_cast<uint16_t>(wv.y & 0xffffu));
                const float w3 = bf16_bits_to_float(static_cast<uint16_t>(wv.y >> 16));
                const float w4 = bf16_bits_to_float(static_cast<uint16_t>(wv.z & 0xffffu));
                const float w5 = bf16_bits_to_float(static_cast<uint16_t>(wv.z >> 16));
                const float w6 = bf16_bits_to_float(static_cast<uint16_t>(wv.w & 0xffffu));
                const float w7 = bf16_bits_to_float(static_cast<uint16_t>(wv.w >> 16));
                for (int t = 0; t < tcnt; ++t)
                {
                    const float *xr = x + static_cast<size_t>(tbase + t) * K + k;
                    const float4 a = *reinterpret_cast<const float4 *>(xr);
                    const float4 b = *reinterpret_cast<const float4 *>(xr + 4);
                    float v = acc[t];
                    v = fmaf(w0, a.x, v);
                    v = fmaf(w1, a.y, v);
                    v = fmaf(w2, a.z, v);
                    v = fmaf(w3, a.w, v);
                    v = fmaf(w4, b.x, v);
                    v = fmaf(w5, b.y, v);
                    v = fmaf(w6, b.z, v);
                    v = fmaf(w7, b.w, v);
                    acc[t] = v;
                }
            }
            for (int t = 0; t < tcnt; ++t)
            {
                float v = warp_sum(acc[t]);
                if (lane == 0)
                    y[static_cast<size_t>(tbase + t) * N + row] = v;
            }
        }

        template <int ChunkBytes, int KConst>
        __global__ void gemv_q8_0_packed_batch_kernel(const int8_t *__restrict__ wq,
                                                      const uint16_t *__restrict__ wd,
                                                      const int8_t *__restrict__ xq,
                                                      const uint16_t *__restrict__ xd,
                                                      float *__restrict__ y, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int K = KConst;
            constexpr int kChunksPerBlock = 32 / ChunkBytes;
            constexpr int chunks = K / ChunkBytes;
            constexpr int blocks = K >> 5;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= N)
                return;
            const int tbase = static_cast<int>(blockIdx.y) * kBatchB;
            const int tcnt = min(kBatchB, T - tbase);
            if (tcnt <= 0)
                return;
            const int8_t *wrow = wq + static_cast<size_t>(row) * K;
            const uint16_t *drow = wd + static_cast<size_t>(row) * blocks;
            float acc[kBatchB];
#pragma unroll
            for (int t = 0; t < kBatchB; ++t)
                acc[t] = 0.0f;
            for (int c = lane; c < chunks; c += 32)
            {
                const int off = c * ChunkBytes;
                const int b = c / kChunksPerBlock;
                const float dw = half_bits_to_float(drow[b]);
                if constexpr (ChunkBytes == 32)
                {
                    const uint4 w0 = *reinterpret_cast<const uint4 *>(wrow + off);
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wrow + off + 16);
                    for (int t = 0; t < tcnt; ++t)
                    {
                        const int tb = tbase + t;
                        const uint4 a0 = *reinterpret_cast<const uint4 *>(
                            xq + static_cast<size_t>(tb) * K + off);
                        const uint4 a1 = *reinterpret_cast<const uint4 *>(
                            xq + static_cast<size_t>(tb) * K + off + 16);
                        int dot = 0;
                        dot = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), dot);
                        dot = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), dot);
                        dot = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), dot);
                        dot = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), dot);
                        dot = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), dot);
                        dot = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), dot);
                        dot = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), dot);
                        dot = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), dot);
                        const float dx = half_bits_to_float(
                            xd[static_cast<size_t>(tb) * blocks + b]);
                        acc[t] = fmaf(static_cast<float>(dot), dw * dx, acc[t]);
                    }
                }
                else if constexpr (ChunkBytes == 16)
                {
                    const uint4 wv = *reinterpret_cast<const uint4 *>(wrow + off);
                    for (int t = 0; t < tcnt; ++t)
                    {
                        const int tb = tbase + t;
                        const uint4 av = *reinterpret_cast<const uint4 *>(
                            xq + static_cast<size_t>(tb) * K + off);
                        int dot = 0;
                        dot = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), dot);
                        dot = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), dot);
                        dot = __dp4a(static_cast<int>(wv.z), static_cast<int>(av.z), dot);
                        dot = __dp4a(static_cast<int>(wv.w), static_cast<int>(av.w), dot);
                        const float dx = half_bits_to_float(
                            xd[static_cast<size_t>(tb) * blocks + b]);
                        acc[t] = fmaf(static_cast<float>(dot), dw * dx, acc[t]);
                    }
                }
                else
                {
                    const uint2 wv = *reinterpret_cast<const uint2 *>(wrow + off);
                    for (int t = 0; t < tcnt; ++t)
                    {
                        const int tb = tbase + t;
                        const uint2 av = *reinterpret_cast<const uint2 *>(
                            xq + static_cast<size_t>(tb) * K + off);
                        int dot = 0;
                        dot = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), dot);
                        dot = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), dot);
                        const float dx = half_bits_to_float(
                            xd[static_cast<size_t>(tb) * blocks + b]);
                        acc[t] = fmaf(static_cast<float>(dot), dw * dx, acc[t]);
                    }
                }
            }
            for (int t = 0; t < tcnt; ++t)
            {
                float v = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0)
                    y[static_cast<size_t>(tbase + t) * N + row] = v;
            }
#else
            (void)wq; (void)wd; (void)xq; (void)xd; (void)y; (void)N; (void)T;
#endif
        }

    __global__ void gemm_splitk_reduce_kernel(const float *__restrict__ parts,
                                              float *__restrict__ y, size_t total, int split_k)
    {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total)
            return;
        float sum = 0.0f;
        for (int z = 0; z < split_k; ++z)
            sum += parts[static_cast<size_t>(z) * total + idx];
        y[idx] = sum;
    }

    __global__ void gemv_q8_0_splitk_reduce_act_quant_kernel(
        const float *__restrict__ parts, int8_t *__restrict__ act_q,
        uint16_t *__restrict__ act_d, float *__restrict__ raw_out, int T, int N, int split_k,
        int raw_off)
    {
        const int t = static_cast<int>(blockIdx.x);
        if (t >= T)
            return;
        const int tid = static_cast<int>(threadIdx.x);
        const int b = tid >> 5;
        const int lane = tid & 31;
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
        const int col = b * 32 + lane;
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(N) + col;
        float p = 0.0f;
        for (int z = 0; z < split_k; ++z)
            p += parts[static_cast<size_t>(z) * total + idx];
        const float zz = p * 0.25f;
        const float v = zz * sigmoidf_dev(zz);
        write_split_block_from_warp(v, lane, act_q + static_cast<size_t>(t) * 256u + b * 32,
                                    act_d + static_cast<size_t>(t) * 8u + b);
        if (b == 0 && lane < N - raw_off)
        {
            const size_t ridx =
                static_cast<size_t>(t) * static_cast<size_t>(N) + raw_off + lane;
            float r = 0.0f;
            for (int z = 0; z < split_k; ++z)
                r += parts[static_cast<size_t>(z) * total + ridx];
            raw_out[ridx] = r;
        }
    }

    } // namespace

    void gemv_q8_0_batch(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y,
                         int T, int device, cudaStream_t stream)
    {
        if (w.K <= 0 || w.N <= 0 || (w.K % 32) != 0 || T <= 0)
            throw std::invalid_argument("gemv_q8_0_batch: invalid shape");
        DeviceGuard guard(device, "gemv_q8_0_batch");
        if (T >= 64 && (w.K % 256) == 0 && w.tc != nullptr)
        {
            if (w.N == 1024 && T > 1600)
            {
                const int rt_count = (w.N + 15) >> 4;
                const dim3 grid(static_cast<unsigned>((T + 63) / 64),
                                static_cast<unsigned>((rt_count + 15) / 16));
                gemm_q8_0_tc_dbl_kernel<false><<<grid, 256, 0, stream>>>(
                    w.tc, xq, xd, y, w.K, w.N, T, 1, nullptr);
            }
            else
            {
                const dim3 grid(static_cast<unsigned>((T + 63) / 64),
                                static_cast<unsigned>((w.N + 127) / 128));
                gemm_q8_0_tc_kernel<false><<<grid, 256, 0, stream>>>(w.tc, xq, xd, y, w.K, w.N,
                                                                     T, 1, nullptr);
            }
        }
        else if (T >= 32 && (w.K % 64) == 0)
        {
            const dim3 grid(static_cast<unsigned>((w.N + 63) / 64),
                            static_cast<unsigned>((T + 63) / 64), 1);
            gemm_q8_0_tiled_kernel<<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, y, w.K, w.N, T, 1);
        }
        else
        {
            const dim3 grid(static_cast<unsigned>((w.N + 7) / 8),
                            static_cast<unsigned>((T + kBatchB - 1) / kBatchB));
            switch (w.K)
            {
            case 256:
                gemv_q8_0_packed_batch_kernel<8, 256><<<grid, 256, 0, stream>>>(
                    w.q, w.d, xq, xd, y, w.N, T);
                break;
            case 512:
                gemv_q8_0_packed_batch_kernel<16, 512><<<grid, 256, 0, stream>>>(
                    w.q, w.d, xq, xd, y, w.N, T);
                break;
            case 2048:
                gemv_q8_0_packed_batch_kernel<32, 2048><<<grid, 256, 0, stream>>>(
                    w.q, w.d, xq, xd, y, w.N, T);
                break;
            case 8192:
                gemv_q8_0_packed_batch_kernel<32, 8192><<<grid, 256, 0, stream>>>(
                    w.q, w.d, xq, xd, y, w.N, T);
                break;
            default:
                throw std::invalid_argument("gemv_q8_0_batch: unsupported K");
            }
        }
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_batch launch", device);
    }

    void gemv_q8_0_batch_splitk(const Q8Packed &w, const int8_t *xq, const uint16_t *xd,
                                float *y, float *scratch, int split_k, int T, int device,
                                cudaStream_t stream)
    {
        if (w.K <= 0 || w.N <= 0 || (w.K % 64) != 0 || T <= 0 || split_k < 1 ||
            ((w.K / 32) % split_k) != 0 || (((w.K / 32) / split_k) & 1) != 0)
            throw std::invalid_argument("gemv_q8_0_batch_splitk: invalid shape");
        if (split_k > 1 && w.tc != nullptr && T >= 64 && (w.K % 256) == 0 &&
            ((w.K / 256) % split_k) == 0)
        {
            DeviceGuard guard(device, "gemv_q8_0_batch_splitk_tc");
            const int split_rt = (w.N + 15) >> 4;
            const int y8 = (split_rt + 7) / 8;
            const int y10 = (split_rt + 9) / 10;
            const dim3 grid(static_cast<unsigned>((T + 63) / 64),
                            static_cast<unsigned>(y10 < y8 ? y10 : y8),
                            static_cast<unsigned>(split_k));
            if (y10 < y8)
                gemm_q8_0_tc_kernel<true, 10><<<grid, 320, 0, stream>>>(
                    w.tc, xq, xd, y, w.K, w.N, T, split_k, scratch);
            else
                gemm_q8_0_tc_kernel<true, 8><<<grid, 256, 0, stream>>>(
                    w.tc, xq, xd, y, w.K, w.N, T, split_k, scratch);
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(w.N);
            const unsigned rgrid = static_cast<unsigned>((total + 255u) / 256u);
            gemm_splitk_reduce_kernel<<<rgrid, 256, 0, stream>>>(scratch, y, total, split_k);
            QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_batch_splitk_tc launch", device);
            return;
        }
        if (split_k == 1 || T < 32 || (T >= 64 && (w.K % 256) == 0))
        {
            gemv_q8_0_batch(w, xq, xd, y, T, device, stream);
            return;
        }
        DeviceGuard guard(device, "gemv_q8_0_batch_splitk");
        const dim3 grid(static_cast<unsigned>((w.N + 63) / 64),
                        static_cast<unsigned>((T + 63) / 64),
                        static_cast<unsigned>(split_k));
        gemm_q8_0_tiled_kernel<<<grid, 256, 0, stream>>>(w.q, w.d, xq, xd, scratch, w.K, w.N, T,
                                                         split_k);
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(w.N);
        const unsigned rgrid = static_cast<unsigned>((total + 255u) / 256u);
        gemm_splitk_reduce_kernel<<<rgrid, 256, 0, stream>>>(scratch, y, total, split_k);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_batch_splitk launch", device);
    }

    void gemv_q8_0_batch_splitk_act_quant(const Q8Packed &w, const int8_t *xq,
                                              const uint16_t *xd, float *raw_out, float *scratch,
                                              int8_t *act_q, uint16_t *act_d, int raw_stride,
                                              int raw_off, int split_k, int T, int device,
                                              cudaStream_t stream)
    {
        if (w.K <= 0 || w.N <= 0 || (w.K % 256) != 0 || T < 64 || split_k < 2 ||
            w.tc == nullptr || w.N != raw_stride || raw_off != 256 ||
            raw_off + 4 > w.N || ((w.K / 256) % split_k) != 0)
            throw std::invalid_argument("gemv_q8_0_batch_splitk_act_quant: invalid shape");
        DeviceGuard guard(device, "gemv_q8_0_batch_splitk_act_quant");
        const int split_rt = (w.N + 15) >> 4;
        const int y8 = (split_rt + 7) / 8;
        const int y10 = (split_rt + 9) / 10;
        const dim3 grid(static_cast<unsigned>((T + 63) / 64),
                        static_cast<unsigned>(y10 < y8 ? y10 : y8),
                        static_cast<unsigned>(split_k));
        if (y10 < y8)
            gemm_q8_0_tc_kernel<true, 10><<<grid, 320, 0, stream>>>(
                w.tc, xq, xd, raw_out, w.K, w.N, T, split_k, scratch);
        else
            gemm_q8_0_tc_kernel<true, 8><<<grid, 256, 0, stream>>>(
                w.tc, xq, xd, raw_out, w.K, w.N, T, split_k, scratch);
        const dim3 rgrid(static_cast<unsigned>(T));
        gemv_q8_0_splitk_reduce_act_quant_kernel<<<rgrid, 256, 0, stream>>>(
            scratch, act_q, act_d, raw_out, T, w.N, split_k, raw_off);
        QWEN4_CHECK(cudaGetLastError(), "gemv_q8_0_batch_splitk_act_quant launch", device);
    }

    void gemm_bf16_batch(const uint16_t *w, const float *x, float *y, int K, int N, int T,
                         int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 8) != 0 || N <= 0 || T <= 0)
            throw std::invalid_argument("gemm_bf16_batch: invalid shape");
        DeviceGuard guard(device, "gemm_bf16_batch");
        if (T >= 32 && (K % 32) == 0)
        {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64),
                            static_cast<unsigned>((T + 63) / 64));
            gemm_bf16_tiled_kernel<<<grid, 128, 0, stream>>>(w, x, y, K, N, T);
        }
        else
        {
            constexpr int BM = 16;
            const dim3 grid(static_cast<unsigned>((N + 7) / 8),
                            static_cast<unsigned>((T + BM - 1) / BM));
            gemm_bf16_batch_kernel<BM><<<grid, 256, 0, stream>>>(w, x, y, K, N, T);
        }
        QWEN4_CHECK(cudaGetLastError(), "gemm_bf16_batch launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
