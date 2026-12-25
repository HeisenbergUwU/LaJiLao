// Turing sm_75 MMQ-style Q4_K x Q8_1 GEMM (I=128 rows, J=32/64 tokens).
//
// Kernel design, shared-memory tile layouts, ldmatrix/MMA fragment mapping and
// stream-K + fixup decomposition are adapted from llama.cpp
// (ggml/src/ggml-cuda/mmq*.cuh, mma.cuh; MIT License).
//
// Adaptations for tc_gemm:
//  * Global Q8_1 layout stays tc_gemm's 36-byte block layout (half d, half s,
//    int8 qs[32]); activations are packed into shared memory per K chunk and
//    qsum is computed once per 32-value block during staging.
//  * Weight and activation scales are stored as FP32 float2 pairs instead of
//    half2 so results match tc_gemm's documented FP32-scale numerics and test
//    tolerances.
//  * Only sm_75-legal instructions are used: ldmatrix and
//    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (2x/4x emulation for
//    m16n8k16 / m16n8k32). No cp.async/TMA/wgmma/BF16/TF32/FP8/redux.

        constexpr int kMmqThreads = 256;
        constexpr int kMmqNWarps = kMmqThreads / 32;
        constexpr int kMmqXStride = 84;          // ints per weight row (64 qs + 16 dm + 4 pad)
        constexpr int kMmqXDmIntOffset = 64;     // float2 dm[8] starts here
        // Per-token per-128-K shared activation layout (44 ints = 176 bytes,
        // 16-byte aligned): ints 0..31 = qs[128] (4 blocks x 8 words), ints
        // 32..39 = float2(d, d*sum(q))[4], ints 40..43 = padding. Stride 44
        // is conflict-free for the B-fragment loads (stride % 8 == 4).
        constexpr int kMmqYStride = 44;
        constexpr int kMmqYHdrInts = 32;         // float2 ds[4] starts here
        constexpr int kMmqFixupNThreads = 256;   // 8 warps

        template <int I, int J>
        struct MmqLayout
        {
            static constexpr int kRowsPerWarp = (J == 16 || (J >= 48 && (J % 16) == 0)) ? 32 : 16;
            static constexpr int kNtx = kRowsPerWarp / 16;
            static constexpr int kRowWarps = I / kRowsPerWarp;
            static constexpr int kTokWarps = kMmqNWarps / kRowWarps;
            static constexpr int kStripsPerWarp = J / (kTokWarps * 8);
            static constexpr int kSumN = kStripsPerWarp * kNtx * 4;
            static constexpr int kYHalfInts = J * kMmqYStride;
            static constexpr int kSharedInts = I * kMmqXStride + 2 * kYHalfInts;
            static constexpr int kSharedBytes = kSharedInts * 4;
            static constexpr int kMinBlocks = (kSharedBytes <= 32768) ? 2 : 1;
        };

        // Unpacks 4 Q4_K scales/mins from the 12-byte scales array (6-bit packed),
        // adapted from llama.cpp unpack_scales_q45_K.
        __device__ __forceinline__ int mmq_unpack_scales_q45_k(int s0, int s1, int s2,
                                                               int ksc)
        {
            const int lsrc = (ksc == 0) ? s0 : (ksc == 1) ? s2 : (ksc == 2) ? s1 : s2;
            const int lsh = (ksc == 3) ? 4 : 0;
            const int usrc = (ksc < 2) ? s0 : s1;
            const int ush = (ksc & 1) * 2;
            return ((lsrc >> lsh) & 0x0F0F0F0F) | ((usrc >> ush) & 0x30303030);
        }

        __device__ __forceinline__ void mmq_ldmatrix_x4(int out[4], const int *p)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                         : "l"(p));
#else
            (void)out;
            (void)p;
#endif
        }

        __device__ __forceinline__ void mmq_mma_m8n8k16_s8(int32_t &d0, int32_t &d1,
                                                            int32_t a, int32_t b)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                         "{%0, %1}, {%2}, {%3}, {%0, %1};"
                         : "+r"(d0), "+r"(d1)
                         : "r"(a), "r"(b));
#else
            (void)a;
            (void)b;
            d0 = d1 = 0;
#endif
        }

        // Turing emulation of m16n8k32 with 4x m8n8k16 (same order as mma.cuh).
        __device__ __forceinline__ void mmq_mma_m16n8k32_turing(int32_t d[4],
                                                                 const int a[4],
                                                                 const int b[2])
        {
            mmq_mma_m8n8k16_s8(d[0], d[1], a[0], b[0]);
            mmq_mma_m8n8k16_s8(d[2], d[3], a[1], b[0]);
            mmq_mma_m8n8k16_s8(d[0], d[1], a[2], b[1]);
            mmq_mma_m8n8k16_s8(d[2], d[3], a[3], b[1]);
        }

        // Pre-pack Q8_1 blocks into 128-value groups of 40 ints: qs[128] in
        // paired B-fragment order (32 ints), then float2(d, d*sum(q))[4].
        // Each warp handles 32 consecutive Q8_1 blocks with coalesced 32-bit
        // global loads/stores through warp-private shared staging buffers.
        __global__ void __launch_bounds__(128)
            q815_to_mmq_packed_kernel(const Q81Block *__restrict__ xq,
                                      int *__restrict__ packed, int K, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            __shared__ int sraw[4][288];
            __shared__ int sout[4][320];
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int total_blocks = T * (K >> 5);
            const int total_chunks = (total_blocks + 31) >> 5;
            const int chunk = static_cast<int>(blockIdx.x) * 4 + warp;
            if (chunk >= total_chunks)
                return;
            int *const raw = sraw[warp];
            int *const out = sout[warp];
            const int base_block = chunk * 32;
            const int total_words = total_blocks * 9;
            const int base_word = base_block * 9;
            const int *const src = reinterpret_cast<const int *>(xq);
#pragma unroll
            for (int it = 0; it < 9; ++it)
            {
                const int widx = base_word + it * 32 + lane;
                raw[it * 32 + lane] = (widx < total_words) ? __ldg(src + widx) : 0;
            }
            __syncwarp();

            const int bid = base_block + lane;
            const bool valid = bid < total_blocks;
            const int *const blk = raw + lane * 9;
            int q[8];
            if (valid)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    q[i] = blk[1 + i];
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    q[i] = 0;
            }
            int qsum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qsum = __dp4a(0x01010101, q[i], qsum);
            const int group = lane >> 2;
            const int lb = lane & 3;
            int *const dst = out + group * 40 + lb * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[((j & 3) << 1) + (j >> 2)] = q[j];
            const uint32_t h = valid ? static_cast<uint32_t>(blk[0]) : 0u;
            const float d = __half2float(
                __ushort_as_half(static_cast<unsigned short>(h & 0xFFFFu)));
            out[group * 40 + 32 + 2 * lb] = __float_as_int(d);
            out[group * 40 + 33 + 2 * lb] =
                __float_as_int(d * static_cast<float>(qsum));
            __syncwarp();

            const int valid_groups = total_blocks / 4 - chunk * 8;
            const int valid_ints = (valid_groups < 8) ? (valid_groups * 40) : 320;
            int *const gdst = packed + static_cast<std::size_t>(chunk) * 320;
#pragma unroll
            for (int it = 0; it < 10; ++it)
            {
                const int idx = it * 32 + lane;
                if (idx < valid_ints)
                    gdst[idx] = out[idx];
            }
#else
            (void)xq;
            (void)packed;
            (void)K;
            (void)T;
#endif
        }

        template <int I, int J>
        __global__ void __launch_bounds__(kMmqThreads, MmqLayout<I, J>::kMinBlocks)
            gemm_q4k_mmq_kernel(const uint8_t *__restrict__ weights,
                                const int *__restrict__ x_packed,
                                float *__restrict__ y,
                                float *__restrict__ tmp_fixup,
                                int K, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            using L = MmqLayout<I, J>;
            constexpr int kNtx = L::kNtx;
            constexpr int kRowsPerWarp = L::kRowsPerWarp;
            constexpr int kTokWarps = L::kTokWarps;
            constexpr int kStripsPerWarp = L::kStripsPerWarp;
            constexpr int kSumN = L::kSumN;
            constexpr int kYHalfInts = L::kYHalfInts;

            extern __shared__ __align__(16) int smem[];
            int *const x_tile = smem;
            int *const y_tile = smem + I * kMmqXStride;

            const int tid = static_cast<int>(threadIdx.x);
            const int warpid = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int tig = lane & 3;
            const int lane_mod16 = lane & 15;
            const int lane_hi = lane >> 4;

            const int nchunks = K >> 8;
            const int groups_per_token = K >> 7;
            const std::size_t rbytes =
                static_cast<std::size_t>(nchunks) * kQ4KBlockBytes;
            const int nti = (N + I - 1) / I;
            const int ntj = (T + J - 1) / J;
            const int ntiles = nti * ntj;
            const int64_t total_work =
                static_cast<int64_t>(ntiles) * static_cast<int64_t>(nchunks);

            const int row_group = warpid / kTokWarps;
            const int tok_group = warpid % kTokWarps;
            const int i0 = row_group * kRowsPerWarp;
            const int joff = tok_group * 8;

            auto process_segment = [&](int64_t tile_id, int kb_begin, int kb_end,
                                       bool write_fixup)
            {
                float acc[kSumN];
#pragma unroll
                for (int i = 0; i < kSumN; ++i)
                    acc[i] = 0.0f;

                const int tile_i = static_cast<int>(tile_id) / ntj;
                const int tile_j = static_cast<int>(tile_id) - tile_i * ntj;
                const int m0 = tile_i * I;
                const int t0 = tile_j * J;
                const int t_rem = T - t0;
                const int T_cur = (t_rem < J) ? t_rem : J;

                constexpr int kRowsPerWarpStage = I / kMmqNWarps;
                constexpr int kBatches = kRowsPerWarpStage / 4;
                constexpr int kActU4PerTok = 20;
                constexpr int kActTotal = J * kActU4PerTok;
                constexpr int kActIters =
                    (kActTotal + kMmqThreads - 1) / kMmqThreads;
                uint4 wq[kBatches];
                uint4 shdr = make_uint4(0u, 0u, 0u, 0u);
                uint4 aq[kActIters];

                auto load_raw = [&](int chunk)
                {
                    const int rloc = lane >> 3;
                    const int seg = lane & 7;
#pragma unroll
                    for (int i = 0; i < kBatches; ++i)
                    {
                        const int r = warpid * kRowsPerWarpStage + i * 4 + rloc;
                        const int row = m0 + r;
                        const int safe_row = (row < N) ? row : 0;
                        const uint8_t *blk =
                            weights + static_cast<std::size_t>(safe_row) * rbytes +
                            static_cast<std::size_t>(chunk) * kQ4KBlockBytes;
                        uint4 v = __ldg(reinterpret_cast<const uint4 *>(blk) + 1 + seg);
                        wq[i] = (row < N) ? v : make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        constexpr int kScaleRowsPerWarp = I / kMmqNWarps;
                        const int r = warpid * kScaleRowsPerWarp + (lane >> 1);
                        const bool active = (lane >> 1) < kScaleRowsPerWarp;
                        if (active)
                        {
                            const int row = m0 + r;
                            const int safe_row = (row < N) ? row : 0;
                            const uint8_t *blk =
                                weights + static_cast<std::size_t>(safe_row) * rbytes +
                                static_cast<std::size_t>(chunk) * kQ4KBlockBytes;
                            uint4 h = __ldg(reinterpret_cast<const uint4 *>(blk));
                            shdr = (row < N) ? h : make_uint4(0u, 0u, 0u, 0u);
                        }
                        else
                            shdr = make_uint4(0u, 0u, 0u, 0u);
                    }
#pragma unroll
                    for (int i = 0; i < kActIters; ++i)
                    {
                        const int f = tid + i * kMmqThreads;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (f < kActTotal)
                        {
                            const int tk = f / kActU4PerTok;
                            const int rem = f - tk * kActU4PerTok;
                            const int half = (rem >= 10) ? 1 : 0;
                            const int segA = rem - half * 10;
                            if (tk < T_cur)
                            {
                                const int *const src_i =
                                    x_packed +
                                    (static_cast<std::size_t>(t0 + tk) *
                                         groups_per_token +
                                     chunk * 2 + half) *
                                        40;
                                v = __ldg(reinterpret_cast<const uint4 *>(src_i) + segA);
                            }
                        }
                        aq[i] = v;
                    }
                };

                auto commit_raw = [&]()
                {
                    constexpr int kScaleRowsPerWarp = I / kMmqNWarps;
                    const int rloc = lane >> 3;
                    const int seg = lane & 7;
                    const int dst_off = (seg >> 1) * 16 + (seg & 1) * 4;
#pragma unroll
                    for (int i = 0; i < kBatches; ++i)
                    {
                        const int r = warpid * kRowsPerWarpStage + i * 4 + rloc;
                        const uint4 v = wq[i];
                        const uint4 lo = make_uint4(v.x & 0x0F0F0F0Fu,
                                                    v.y & 0x0F0F0F0Fu,
                                                    v.z & 0x0F0F0F0Fu,
                                                    v.w & 0x0F0F0F0Fu);
                        const uint4 hi = make_uint4((v.x >> 4) & 0x0F0F0F0Fu,
                                                    (v.y >> 4) & 0x0F0F0F0Fu,
                                                    (v.z >> 4) & 0x0F0F0F0Fu,
                                                    (v.w >> 4) & 0x0F0F0F0Fu);
                        int *const dst = x_tile + r * kMmqXStride + dst_off;
                        *reinterpret_cast<uint4 *>(dst) = lo;
                        *reinterpret_cast<uint4 *>(dst + 8) = hi;
                    }
                    {
                        const int r = warpid * kScaleRowsPerWarp + (lane >> 1);
                        const int ksc = lane & 1;
                        if ((lane >> 1) < kScaleRowsPerWarp)
                        {
                            const int s0 = static_cast<int>(shdr.y);
                            const int s1 = static_cast<int>(shdr.z);
                            const int s2 = static_cast<int>(shdr.w);
                            const int sc32 = mmq_unpack_scales_q45_k(s0, s1, s2, ksc);
                            const int m32 = mmq_unpack_scales_q45_k(s0, s1, s2, ksc + 2);
                            const float d = __half2float(__ushort_as_half(
                                static_cast<unsigned short>(shdr.x & 0xFFFFu)));
                            const float dmin = __half2float(__ushort_as_half(
                                static_cast<unsigned short>(shdr.x >> 16)));
                            const uint8_t *sc8 =
                                reinterpret_cast<const uint8_t *>(&sc32);
                            const uint8_t *m8 =
                                reinterpret_cast<const uint8_t *>(&m32);
                            float *const dmp = reinterpret_cast<float *>(
                                x_tile + r * kMmqXStride + kMmqXDmIntOffset);
                            *reinterpret_cast<float4 *>(dmp + 8 * ksc) = make_float4(
                                d * static_cast<float>(sc8[0]),
                                -(dmin * static_cast<float>(m8[0])),
                                d * static_cast<float>(sc8[1]),
                                -(dmin * static_cast<float>(m8[1])));
                            *reinterpret_cast<float4 *>(dmp + 8 * ksc + 4) =
                                make_float4(
                                    d * static_cast<float>(sc8[2]),
                                    -(dmin * static_cast<float>(m8[2])),
                                    d * static_cast<float>(sc8[3]),
                                    -(dmin * static_cast<float>(m8[3])));
                        }
                    }
#pragma unroll
                    for (int i = 0; i < kActIters; ++i)
                    {
                        const int f = tid + i * kMmqThreads;
                        if (f < kActTotal)
                        {
                            const int tk = f / kActU4PerTok;
                            const int rem = f - tk * kActU4PerTok;
                            const int half = (rem >= 10) ? 1 : 0;
                            const int segA = rem - half * 10;
                            int *const dst_i = y_tile + half * kYHalfInts +
                                               tk * kMmqYStride + segA * 4;
                            *reinterpret_cast<uint4 *>(dst_i) = aq[i];
                        }
                    }
                };

                load_raw(kb_begin);
                commit_raw();
                __syncthreads();

                for (int chunk = kb_begin; chunk < kb_end; ++chunk)
                {
                    if (chunk + 1 < kb_end)
                        load_raw(chunk + 1);

#pragma unroll 1
                    for (int half = 0; half < 2; ++half)
                    {
                        const int *const yhalf = y_tile + half * kYHalfInts;
#pragma unroll
                        for (int ks = 0; ks < 4; ++ks)
                        {
                            int Aregs[kNtx][4];
                            float2 dmA[kNtx][2];
#pragma unroll
                            for (int n = 0; n < kNtx; ++n)
                            {
                                const int rowbase = i0 + n * 16;
                                const int *p =
                                    x_tile + (rowbase + lane_mod16) * kMmqXStride +
                                    half * 32 + ks * 8 + lane_hi * 4;
                                mmq_ldmatrix_x4(Aregs[n], p);
#pragma unroll
                                for (int lrow = 0; lrow < 2; ++lrow)
                                {
                                    const int row = rowbase + lrow * 8 + g;
                                    const float2 *dm = reinterpret_cast<const float2 *>(
                                        x_tile + row * kMmqXStride +
                                        kMmqXDmIntOffset);
                                    dmA[n][lrow] = dm[half * 4 + ks];
                                }
                            }
#pragma unroll
                            for (int strip = 0; strip < kStripsPerWarp; ++strip)
                            {
                                const int j0 = strip * kTokWarps * 8;
                                const int tokB = joff + j0 + g;
                                const uint2 b2 = *reinterpret_cast<const uint2 *>(
                                    yhalf + tokB * kMmqYStride + ks * 8 + 2 * tig);
                                int B[2] = {static_cast<int>(b2.x),
                                            static_cast<int>(b2.y)};
                                const int tok0 = joff + j0 + 2 * tig;
                                const float2 *const h0 =
                                    reinterpret_cast<const float2 *>(
                                        yhalf + tok0 * kMmqYStride + kMmqYHdrInts);
                                const float2 *const h1 =
                                    reinterpret_cast<const float2 *>(
                                        yhalf + (tok0 + 1) * kMmqYStride +
                                        kMmqYHdrInts);
                                float2 dsB[2] = {h0[ks], h1[ks]};
#pragma unroll
                                for (int n = 0; n < kNtx; ++n)
                                {
                                    int C[4] = {0, 0, 0, 0};
                                    mmq_mma_m16n8k32_turing(C, Aregs[n], B);
                                    const int base_idx = (strip * kNtx + n) * 4;
#pragma unroll
                                    for (int l = 0; l < 4; ++l)
                                    {
                                        const float2 dm = dmA[n][l >> 1];
                                        const float2 ds = dsB[l & 1];
                                        acc[base_idx + l] = fmaf(
                                            dm.x * ds.x, static_cast<float>(C[l]),
                                            fmaf(dm.y, ds.y, acc[base_idx + l]));
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (chunk + 1 < kb_end)
                    {
                        commit_raw();
                        __syncthreads();
                    }
                }

                // Write back this segment's partial sum either to y (a tile
                // whose remainder is completed here) or to the fixup buffer.
                const int tile_i_d = static_cast<int>(tile_id) / ntj;
                const int tile_j_d = static_cast<int>(tile_id) - tile_i_d * ntj;
                const int m0_d = tile_i_d * I;
                const int t0_d = tile_j_d * J;
#pragma unroll
                for (int strip = 0; strip < kStripsPerWarp; ++strip)
                {
                    const int j0 = strip * kTokWarps * 8;
#pragma unroll
                    for (int n = 0; n < kNtx; ++n)
                    {
#pragma unroll
                        for (int l = 0; l < 4; ++l)
                        {
                            const int j = j0 + joff + 2 * tig + (l & 1);
                            const int i = i0 + n * 16 + ((l >> 1) * 8) + g;
                            const float val = acc[(strip * kNtx + n) * 4 + l];
                            if (write_fixup)
                            {
                                tmp_fixup[static_cast<std::size_t>(blockIdx.x) *
                                              (J * I) +
                                          static_cast<std::size_t>(j) * I + i] = val;
                            }
                            else
                            {
                                const int row = m0_d + i;
                                const int tok = t0_d + j;
                                if (row < N && tok < T)
                                    y[static_cast<std::size_t>(tok) * N + row] = val;
                            }
                        }
                    }
                }
            };

            int64_t kbc =
                (static_cast<int64_t>(blockIdx.x) * total_work) /
                static_cast<int64_t>(gridDim.x);
            const int64_t kbc_stop =
                (static_cast<int64_t>(blockIdx.x + 1) * total_work) /
                static_cast<int64_t>(gridDim.x);

            while (kbc < kbc_stop)
            {
                const int64_t tile_id = kbc / nchunks;
                const int kb_start = static_cast<int>(kbc % nchunks);
                const int64_t tile_end =
                    (tile_id + 1) * static_cast<int64_t>(nchunks);
                const int64_t block_rem = kbc_stop - kbc;
                const int64_t tile_rem = tile_end - kbc;
                int kb_end;
                bool write_fixup;
                if (block_rem >= tile_rem)
                {
                    kb_end = nchunks;
                    write_fixup = false;
                    kbc += tile_rem;
                }
                else
                {
                    kb_end = kb_start + static_cast<int>(block_rem);
                    write_fixup = true;
                    kbc += block_rem;
                }
                process_segment(tile_id, kb_start, kb_end, write_fixup);
            }
#else
            (void)weights;
            (void)x_packed;
            (void)y;
            (void)tmp_fixup;
            (void)K;
            (void)N;
            (void)T;
#endif
        }

        template <int I, int J>
        __global__ void __launch_bounds__(kMmqFixupNThreads, 1)
            gemm_q4k_mmq_fixup_kernel(const float *__restrict__ tmp_last_tile,
                                      float *__restrict__ y, int K, int N, int T)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            constexpr int kNWarpsFixup = kMmqFixupNThreads / 32;
            const int lane = static_cast<int>(threadIdx.x);
            const int wy = static_cast<int>(threadIdx.y);
            const int row = static_cast<int>(blockIdx.y) * 32 + lane;
            const int nchunks = K >> 8;
            const int nti = (N + I - 1) / I;
            const int ntj = (T + J - 1) / J;
            const int64_t total_work =
                static_cast<int64_t>(nti) * ntj * static_cast<int64_t>(nchunks);

            const int64_t kbc0 =
                (static_cast<int64_t>(blockIdx.x) * total_work) /
                static_cast<int64_t>(gridDim.x);
            const int64_t kbc0_stop =
                (static_cast<int64_t>(blockIdx.x + 1) * total_work) /
                static_cast<int64_t>(gridDim.x);

            const bool did_not_have_data = (kbc0 == kbc0_stop);
            const bool wrote_beginning = ((kbc0 % nchunks) == 0);
            const bool did_not_write_last =
                ((kbc0 / nchunks) == (kbc0_stop / nchunks)) &&
                ((kbc0_stop % nchunks) != 0);
            if (did_not_have_data || wrote_beginning || did_not_write_last)
                return;

            float sum[J / kNWarpsFixup];
#pragma unroll
            for (int i = 0; i < J / kNWarpsFixup; ++i)
                sum[i] = 0.0f;

            bool any_fixup = false;
            int64_t bidx = static_cast<int64_t>(blockIdx.x) - 1;
            int64_t kbc_stop_scan = kbc0;
            while (bidx >= 0)
            {
                const int64_t kbc =
                    (bidx * total_work) / static_cast<int64_t>(gridDim.x);
                if (kbc == kbc_stop_scan)
                {
                    --bidx;
                    kbc_stop_scan = kbc;
                    continue;
                }
                any_fixup = true;
                const float *src =
                    tmp_last_tile + static_cast<std::size_t>(bidx) * (J * I) + row;
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += kNWarpsFixup)
                    sum[j0 / kNWarpsFixup] +=
                        src[static_cast<std::size_t>(j0 + wy) * I];
                if (((kbc % nchunks) == 0) || ((kbc / nchunks) < (kbc0 / nchunks)))
                    break;
                --bidx;
                kbc_stop_scan = kbc;
            }
            if (!any_fixup)
                return;

            const int64_t tile_id = kbc0 / nchunks;
            const int tile_i = static_cast<int>(tile_id) / ntj;
            const int tile_j = static_cast<int>(tile_id) - tile_i * ntj;
            const int out_row = tile_i * I + row;
            if (out_row >= N)
                return;
            const int t0 = tile_j * J;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += kNWarpsFixup)
            {
                const int tok = t0 + j0 + wy;
                if (tok < T)
                    y[static_cast<std::size_t>(tok) * N + out_row] +=
                        sum[j0 / kNWarpsFixup];
            }
#else
            (void)tmp_last_tile;
            (void)y;
            (void)K;
            (void)N;
            (void)T;
#endif
        }

        // Host-side device info / dynamic shared-memory configuration caches.
        struct MmqHostCache
        {
            std::mutex mu;
            bool info_ready[128] = {};
            int nsm[128] = {};
        };

        MmqHostCache &mmq_host_cache()
        {
            static MmqHostCache cache;
            return cache;
        }

        // Per-(device, stream) workspace cache. Stream ordering makes reuse
        // safe; old buffers are retired (not freed) until process exit so an
        // in-flight kernel on the stream can never observe a freed buffer.
        struct MmqWorkspace
        {
            void *ptr = nullptr;
            std::size_t bytes = 0;
            int device = 0;
            ~MmqWorkspace()
            {
                if (ptr != nullptr)
                {
                    int current = -1;
                    if (cudaGetDevice(&current) == cudaSuccess)
                    {
                        (void)cudaSetDevice(device);
                        (void)cudaFree(ptr);
                        (void)cudaSetDevice(current);
                    }
                    else
                        (void)cudaFree(ptr);
                }
            }
            MmqWorkspace(const MmqWorkspace &) = delete;
            MmqWorkspace &operator=(const MmqWorkspace &) = delete;
            MmqWorkspace() = default;
        };

        struct MmqWorkspaceCache
        {
            std::mutex mu;
            std::map<std::pair<int, std::uintptr_t>,
                     std::vector<std::unique_ptr<MmqWorkspace>>>
                map;

            void *get(int device_id, cudaStream_t stream, std::size_t bytes)
            {
                std::lock_guard<std::mutex> lock(mu);
                auto &list =
                    map[std::make_pair(device_id,
                                       reinterpret_cast<std::uintptr_t>(stream))];
                for (auto it = list.rbegin(); it != list.rend(); ++it)
                {
                    if ((*it)->bytes >= bytes)
                        return (*it)->ptr;
                }
                auto ws = std::make_unique<MmqWorkspace>();
                TC_GEMM_CUDA_CHECK(cudaMalloc(&ws->ptr, bytes ? bytes : 1),
                                   "gemm_q4k_q8_1 workspace alloc", device_id,
                                   bytes);
                ws->bytes = bytes;
                ws->device = device_id;
                void *ret = ws->ptr;
                list.push_back(std::move(ws));
                return ret;
            }
        };

        // Separate caches so implicitly-packed and fixup workspaces can never
        // alias when both are live in the same call/stream.
        MmqWorkspaceCache &mmq_packed_cache()
        {
            static MmqWorkspaceCache cache;
            return cache;
        }

        MmqWorkspaceCache &mmq_fixup_cache()
        {
            static MmqWorkspaceCache cache;
            return cache;
        }

        std::mutex &mmq_launch_mutex()
        {
            static std::mutex mu;
            return mu;
        }

        int mmq_get_nsm(int device_id, const char *op)
        {
            MmqHostCache &cache = mmq_host_cache();
            std::lock_guard<std::mutex> lock(cache.mu);
            if (device_id >= 0 && device_id < 128 && cache.info_ready[device_id])
                return cache.nsm[device_id];
            int val = 0;
            const cudaError_t err =
                cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device_id);
            if (err != cudaSuccess)
                throw_cuda_error(err, "cudaDeviceGetAttribute(MultiProcessorCount)", op,
                                 device_id, 0, __FILE__, __LINE__);
            if (device_id >= 0 && device_id < 128)
            {
                cache.info_ready[device_id] = true;
                cache.nsm[device_id] = val;
            }
            return val;
        }

        template <int I, int J>
        void mmq_configure_smem(int device_id, const char *op)
        {
            constexpr int kBytes = MmqLayout<I, J>::kSharedBytes;
            static bool ready[128] = {};
            MmqHostCache &cache = mmq_host_cache();
            std::lock_guard<std::mutex> lock(cache.mu);
            if (device_id >= 0 && device_id < 128 && ready[device_id])
                return;
            const cudaError_t err = cudaFuncSetAttribute(
                gemm_q4k_mmq_kernel<I, J>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
            if (err != cudaSuccess)
                throw_cuda_error(err,
                                 "cudaFuncSetAttribute(gemm_q4k_mmq_kernel, max dynamic smem)",
                                 op, device_id, kBytes, __FILE__, __LINE__);
            if (device_id >= 0 && device_id < 128)
                ready[device_id] = true;
        }

        void launch_mmq_prepack_kernel(const Q81Block *xq, int *packed, int K, int T,
                                       cudaStream_t stream)
        {
            const int nblocks32 = T * (K >> 5);
            const int prepass_chunks = (nblocks32 + 31) / 32;
            const unsigned prepass_grid =
                static_cast<unsigned>((prepass_chunks + 3) / 4);
            q815_to_mmq_packed_kernel<<<prepass_grid, 128, 0, stream>>>(
                xq, packed, K, T);
        }

        // Runs MMQ + optional Stream-K fixup on an already-prepacked activation.
        template <int I, int J>
        void launch_q4k_mmq_packed(const uint8_t *w, const int *x_packed, float *y,
                                   int K, int N, int T, int device_id,
                                   cudaStream_t stream, const char *op)
        {
            constexpr int kSharedBytes = MmqLayout<I, J>::kSharedBytes;
            std::lock_guard<std::mutex> launch_lock(mmq_launch_mutex());
            mmq_configure_smem<I, J>(device_id, op);
            const int nsm = mmq_get_nsm(device_id, op);
            const int nchunks = K >> 8;
            const int nti = (N + I - 1) / I;
            const int ntj = (T + J - 1) / J;
            const int ntiles = nti * ntj;
            const int64_t nwork = static_cast<int64_t>(ntiles) * nchunks;
            const int waves = (ntiles + nsm - 1) / nsm;
            const int eff = 100 * ntiles / (nsm * waves);
            int nblocks;
            if (eff >= 90)
                nblocks = ntiles;
            else if (ntiles < nsm)
            {
                const int mult = nsm / ntiles;
                if (mult >= 2)
                    nblocks = ntiles * mult;
                else
                    nblocks = (nwork < nsm) ? static_cast<int>(nwork) : nsm;
            }
            else
                nblocks = (nwork < nsm) ? static_cast<int>(nwork) : nsm;
            if (nblocks > nwork)
                nblocks = static_cast<int>(nwork);
            if (nblocks < 1)
                nblocks = 1;
            const bool fixup_needed = (ntiles % nblocks) != 0;

            const std::size_t tmp_bytes =
                fixup_needed
                    ? static_cast<std::size_t>(nblocks) * J * I * sizeof(float)
                    : 0u;
            float *const tmp_fixup =
                fixup_needed
                    ? static_cast<float *>(
                          mmq_fixup_cache().get(device_id, stream, tmp_bytes))
                    : nullptr;

            gemm_q4k_mmq_kernel<I, J><<<nblocks, kMmqThreads, kSharedBytes, stream>>>(
                w, x_packed, y, tmp_fixup, K, N, T);

            if (fixup_needed)
            {
                const dim3 grid(static_cast<unsigned>(nblocks),
                                static_cast<unsigned>(I / 32));
                const dim3 block(32, kMmqFixupNThreads / 32);
                gemm_q4k_mmq_fixup_kernel<I, J>
                    <<<grid, block, 0, stream>>>(tmp_fixup, y, K, N, T);
            }
        }

        template <int I, int J>
        void launch_q4k_mmq(const uint8_t *w, const Q81Block *xq, float *y,
                            int K, int N, int T, int device_id, cudaStream_t stream,
                            const char *op)
        {
            const int groups = T * (K >> 7);
            const std::size_t packed_bytes =
                static_cast<std::size_t>(groups) * 40 * sizeof(int);
            int *const x_packed = static_cast<int *>(
                mmq_packed_cache().get(device_id, stream, packed_bytes));
            launch_mmq_prepack_kernel(xq, x_packed, K, T, stream);
            launch_q4k_mmq_packed<I, J>(w, x_packed, y, K, N, T, device_id, stream, op);
        }
