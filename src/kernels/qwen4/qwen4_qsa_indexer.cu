// Qwen4-35B-A3B operator kernels for Turing sm_75.
#include "qwen4_qsa_device.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        // ---------------- Long-context QSA indexer ----------------
        __global__ void qsa_indexer_append_cells_kernel(
            const float *__restrict__ raw_key, float *__restrict__ tail,
            float *__restrict__ dead, float *__restrict__ pooled,
            const float *__restrict__ k_norm, int base_pos, int T, int max_cells)
        {
            const int cell = static_cast<int>(blockIdx.x);
            const int d = static_cast<int>(threadIdx.x);
            if (d >= 128)
                return;
            const int lane = d & 31;
            const int warp = d >> 5;
            const int t0 = cell * 4;
            if (t0 >= T)
                return;
            const int b = base_pos / 4 + cell;
            const int pos0 = base_pos + t0;
            __shared__ float vals[128];
            __shared__ float partials[4];
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                x[i] = half_bits_to_float(float_to_half_bits(
                    raw_key[static_cast<size_t>(t0 + i) * 128 + d]));
            float sum = __fadd_rn(x[0], x[1]);
            sum = __fadd_rn(sum, x[2]);
            sum = __fadd_rn(sum, x[3]);
            const float mean = 0.25f * sum;
            float ss = warp_sum(mean * mean);
            if (lane == 0)
                partials[warp] = ss;
            __syncthreads();
            const float total = partials[0] + partials[1] + partials[2] + partials[3];
            const float scale = rsqrtf(total / 128.0f + 1e-6f);
            vals[d] = scale * mean * k_norm[d];
            __syncthreads();
            const int rope_pos = b * 4;
            float y = vals[d];
            if (d < 64)
            {
                const int pair = d & 31;
                const float ang = static_cast<float>(rope_pos) * indexer_inv_freq(pair);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = vals[pair], z = vals[pair + 32];
                y = (d < 32) ? (a * cs - z * sn) : (a * sn + z * cs);
            }
            pooled[static_cast<size_t>(b) * 128 + d] = y;
            const int ncells = T / 4;
            if (cell == ncells - 1)
            {
                float dead_val;
                if (base_pos == 0)
                {
                    const float in0 = half_bits_to_float(
                        float_to_half_bits(raw_key[d]));
                    float ds = __fadd_rn(in0, in0);
                    ds = __fadd_rn(ds, in0);
                    ds = __fadd_rn(ds, in0);
                    const float dm = 0.25f * ds;
                    float dss = warp_sum(dm * dm);
                    if (lane == 0)
                        partials[warp] = dss;
                    __syncthreads();
                    const float dt = partials[0] + partials[1] + partials[2] + partials[3];
                    const float dscale = rsqrtf(dt / 128.0f + 1e-6f);
                    vals[d] = dscale * dm * k_norm[d];
                    __syncthreads();
                    float dy = vals[d];
                    if (d < 64)
                    {
                        const int pair = d & 31;
                        const float a = vals[pair], z = vals[pair + 32];
                        dy = (d < 32) ? a : z;
                    }
                    dead_val = dy;
                    dead[d] = dy;
                }
                else
                {
                    dead_val = dead[d];
                }
                pooled[static_cast<size_t>(b + 1) * 128 + d] = dead_val;
                tail[0 * 128 + d] = x[0];
                tail[1 * 128 + d] = x[1];
                tail[2 * 128 + d] = x[2];
            }
            (void)pos0;
            (void)max_cells;
        }

        __global__ void qsa_indexer_append_batch_kernel(
            const float *__restrict__ raw_key, float *__restrict__ tail,
            float *__restrict__ dead, float *__restrict__ pooled,
            const float *__restrict__ k_norm, int base_pos, int T, int max_cells)
        {
            const int d = static_cast<int>(threadIdx.x);
            if (d >= 128)
                return;
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float vals[128];
            __shared__ float partials[4];
            for (int t = 0; t < T; ++t)
            {
                const int pos = base_pos + t;
                if (pos < 0 || pos >= max_cells)
                    continue;
                const int slot = pos & 3;
                const float incoming =
                    half_bits_to_float(float_to_half_bits(raw_key[static_cast<size_t>(t) * 128 + d]));
                if (slot < 3)
                    tail[slot * 128 + d] = incoming;
                if (pos == 0 || slot == 3)
                {
                    float sum;
                    if (pos == 0)
                        sum = incoming;
                    else
                        sum = tail[d];
#pragma unroll
                    for (int j = 1; j < 4; ++j)
                    {
                        const float v = (pos == 0 || j == 3) ? incoming : tail[j * 128 + d];
                        sum = __fadd_rn(sum, v);
                    }
                    const float mean = 0.25f * sum;
                    float ss = warp_sum(mean * mean);
                    if (lane == 0)
                        partials[warp] = ss;
                    __syncthreads();
                    const float total = partials[0] + partials[1] + partials[2] + partials[3];
                    const float scale = rsqrtf(total / 128.0f + 1e-6f);
                    vals[d] = scale * mean * k_norm[d];
                    __syncthreads();
                    const int b = pos / 4;
                    const int rope_pos = (pos == 0) ? 0 : (b * 4);
                    float y = vals[d];
                    if (d < 64)
                    {
                        const int pair = d & 31;
                        const float ang = static_cast<float>(rope_pos) * indexer_inv_freq(pair);
                        const float cs = cosf(ang), sn = sinf(ang);
                        const float a = vals[pair], z = vals[pair + 32];
                        y = (d < 32) ? (a * cs - z * sn) : (a * sn + z * cs);
                    }
                    pooled[static_cast<size_t>(b) * 128 + d] = y;
                    if (pos == 0)
                        dead[d] = y;
                    else
                        pooled[static_cast<size_t>(b + 1) * 128 + d] = dead[d];
                }
                if (T > 1)
                    __syncthreads();
            }
        }

        __global__ void qsa_indexer_q_prep_batch_kernel(
            const float *__restrict__ raw_q, const float *__restrict__ q_norm, int base_pos,
            float *__restrict__ q_out, int T)
        {
            const int h = static_cast<int>(blockIdx.x);
            const int t = static_cast<int>(blockIdx.y);
            if (t >= T)
                return;
            const int d = static_cast<int>(threadIdx.x);
            if (d >= 128)
                return;
            const int lane = d & 31;
            const int warp = d >> 5;
            __shared__ float vals[128];
            __shared__ float partials[4];
            const float qv = raw_q[static_cast<size_t>(t) * 512 + h * 128 + d];
            float ss = warp_sum(qv * qv);
            if (lane == 0)
                partials[warp] = ss;
            __syncthreads();
            const float total = partials[0] + partials[1] + partials[2] + partials[3];
            const float inv = rsqrtf(total / 128.0f + 1e-6f);
            vals[d] = qv * inv * q_norm[d];
            __syncthreads();
            float y = vals[d];
            if (d < 64)
            {
                const int pair = d & 31;
                const float ang = static_cast<float>(base_pos + t) * indexer_inv_freq(pair);
                const float cs = cosf(ang), sn = sinf(ang);
                const float a = vals[pair], z = vals[pair + 32];
                y = (d < 32) ? (a * cs - z * sn) : (a * sn + z * cs);
            }
            q_out[static_cast<size_t>(t) * 512 + h * 128 + d] = y;
        }

        __global__ void qsa_indexer_scores_batch_kernel(
            const float *__restrict__ pooled, const float *__restrict__ dead,
            const float *__restrict__ q_idx, int base_pos, int max_blocks,
            float *__restrict__ scores, int T)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ float qs[512];
            for (int i = tid; i < 512; i += 256)
                qs[i] = q_idx[static_cast<size_t>(t) * 512 + i];
            __syncthreads();
            const int n_kv = base_pos + t + 1;
            const int n_bid = n_kv / 4;
            const int nb = n_bid + 1;
            float *out = scores + static_cast<size_t>(t) * max_blocks;
            float4 q4[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                q4[h] = *reinterpret_cast<const float4 *>(qs + h * 128 + lane * 4);
            for (int b = warp; b < nb; b += 8)
            {
                const float *key = (b == n_bid) ? dead : pooled + static_cast<size_t>(b) * 128;
                float score = qsa_indexer_key_score(key, q4, lane);
                if (lane == 0)
                {
                    if (b == n_bid && (n_kv & 3) != 0)
                        score += 1e9f;
                    out[b] = score;
                }
            }
        }

        template <int KT>
        __global__ void qsa_indexer_scores_l16_kernel(
            const float *__restrict__ pooled, const float *__restrict__ dead,
            const float *__restrict__ q_idx, int base_pos, int max_blocks,
            float *__restrict__ scores, int T)
        {
            const int t0 = static_cast<int>(blockIdx.x) * KT;
            if (t0 >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int half = lane >> 4;
            const int l16 = lane & 15;
            __shared__ float qs[KT][512];
            for (int i = tid; i < KT * 128; i += 256)
            {
                const int tk = i >> 7;
                const int c = i & 127;
                const int tt = t0 + tk;
                const int swc = c ^ ((c >> 3) & 7);
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (tt < T)
                    v = *reinterpret_cast<const float4 *>(
                        q_idx + static_cast<size_t>(tt) * 512 + c * 4);
                *reinterpret_cast<float4 *>(qs[tk] + swc * 4) = v;
            }
            __syncthreads();
            float4 qa[KT][2][2];
#pragma unroll
            for (int p = 0; p < 2; ++p)
            {
                const int h = half + 2 * p;
                const int ca = h * 32 + l16;
                const int cb = ca + 16;
                const int swa = ca ^ ((ca >> 3) & 7);
                const int swb = cb ^ ((cb >> 3) & 7);
#pragma unroll
                for (int tk = 0; tk < KT; ++tk)
                {
                    qa[tk][p][0] = *reinterpret_cast<const float4 *>(qs[tk] + swa * 4);
                    qa[tk][p][1] = *reinterpret_cast<const float4 *>(qs[tk] + swb * 4);
                }
            }
            int n_kv[KT], n_bid[KT], nb[KT];
            int pool_end = 0x7fffffff;
            int nb_max = 0;
#pragma unroll
            for (int tk = 0; tk < KT; ++tk)
            {
                const int tt = t0 + tk;
                if (tt < T)
                {
                    n_kv[tk] = base_pos + tt + 1;
                    n_bid[tk] = n_kv[tk] / 4;
                    nb[tk] = n_bid[tk] + 1;
                    if (n_bid[tk] < pool_end)
                        pool_end = n_bid[tk];
                    if (nb[tk] > nb_max)
                        nb_max = nb[tk];
                }
                else
                {
                    n_kv[tk] = 0;
                    n_bid[tk] = 0;
                    nb[tk] = 0;
                }
            }
            if (pool_end == 0x7fffffff)
                pool_end = 0;
#pragma unroll 8
            for (int b = warp; b < pool_end; b += 8)
            {
                const float *kp = pooled + static_cast<size_t>(b) * 128 + l16 * 4;
                const float4 k0 = *reinterpret_cast<const float4 *>(kp);
                const float4 k1 = *reinterpret_cast<const float4 *>(kp + 64);
#pragma unroll
                for (int tk = 0; tk < KT; ++tk)
                {
                    float d0 = k0.x * qa[tk][0][0].x + k0.y * qa[tk][0][0].y +
                               k0.z * qa[tk][0][0].z + k0.w * qa[tk][0][0].w;
                    d0 = fmaf(k1.x, qa[tk][0][1].x, d0);
                    d0 = fmaf(k1.y, qa[tk][0][1].y, d0);
                    d0 = fmaf(k1.z, qa[tk][0][1].z, d0);
                    d0 = fmaf(k1.w, qa[tk][0][1].w, d0);
                    float d1 = k0.x * qa[tk][1][0].x + k0.y * qa[tk][1][0].y +
                               k0.z * qa[tk][1][0].z + k0.w * qa[tk][1][0].w;
                    d1 = fmaf(k1.x, qa[tk][1][1].x, d1);
                    d1 = fmaf(k1.y, qa[tk][1][1].y, d1);
                    d1 = fmaf(k1.z, qa[tk][1][1].z, d1);
                    d1 = fmaf(k1.w, qa[tk][1][1].w, d1);
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1)
                    {
                        d0 += __shfl_xor_sync(0xffffffffu, d0, off, 16);
                        d1 += __shfl_xor_sync(0xffffffffu, d1, off, 16);
                    }
                    float r0 = d0 > 0.0f ? d0 : 0.0f;
                    float r1 = d1 > 0.0f ? d1 : 0.0f;
                    r0 += __shfl_xor_sync(0xffffffffu, r0, 16);
                    r1 += __shfl_xor_sync(0xffffffffu, r1, 16);
                    const float score = r0 + r1;
                    if (lane == 0 && t0 + tk < T)
                        scores[static_cast<size_t>(t0 + tk) * max_blocks + b] = score;
                }
            }
            if (warp == 0)
            {
#pragma unroll
                for (int tk = 0; tk < KT; ++tk)
                {
                    const int tt = t0 + tk;
                    if (tt >= T)
                        continue;
                    float *out = scores + static_cast<size_t>(tt) * max_blocks;
                    for (int b = pool_end; b < nb[tk]; ++b)
                    {
                        const float *key = (b == n_bid[tk])
                                               ? dead
                                               : pooled + static_cast<size_t>(b) * 128;
                        const float *kp = key + l16 * 4;
                        const float4 k0 = *reinterpret_cast<const float4 *>(kp);
                        const float4 k1 = *reinterpret_cast<const float4 *>(kp + 64);
                        float score = 0.0f;
#pragma unroll
                        for (int p = 0; p < 2; ++p)
                        {
                            float d = k0.x * qa[tk][p][0].x + k0.y * qa[tk][p][0].y +
                                      k0.z * qa[tk][p][0].z + k0.w * qa[tk][p][0].w;
                            d = fmaf(k1.x, qa[tk][p][1].x, d);
                            d = fmaf(k1.y, qa[tk][p][1].y, d);
                            d = fmaf(k1.z, qa[tk][p][1].z, d);
                            d = fmaf(k1.w, qa[tk][p][1].w, d);
#pragma unroll
                            for (int off = 8; off > 0; off >>= 1)
                                d += __shfl_xor_sync(0xffffffffu, d, off, 16);
                            float r = d > 0.0f ? d : 0.0f;
                            r += __shfl_xor_sync(0xffffffffu, r, 16);
                            score += r;
                        }
                        if (lane == 0)
                        {
                            if (b == n_bid[tk] && (n_kv[tk] & 3) != 0)
                                score += 1e9f;
                            out[b] = score;
                        }
                    }
                }
            }
            (void)nb_max;
        }

        template <bool Cache>
        __global__ void qsa_indexer_topk_batch_kernel(
            const float *__restrict__ scores, int base_pos, int max_blocks, int cap,
            int32_t *__restrict__ ids, int T)
        {
            const int t = static_cast<int>(blockIdx.x);
            if (t >= T)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const int64_t n_kv = static_cast<int64_t>(base_pos) + t + 1;
            const int64_t width = n_kv < kQsaSelectionWidth ? n_kv : kQsaSelectionWidth;
            int32_t *out = ids + static_cast<size_t>(t) * cap;
            const float *sc = scores + static_cast<size_t>(t) * max_blocks;
            if (n_kv <= width)
            {
                for (int64_t j = tid; j < n_kv; j += static_cast<int64_t>(blockDim.x))
                    out[j] = static_cast<int32_t>(j);
                return;
            }
            const int64_t n_bid = n_kv / 4;
            const int nb = static_cast<int>(n_bid + 1);
            __shared__ uint32_t s_keys[4096];
            __shared__ int hist[256];
            if constexpr (Cache)
            {
                for (int b = tid; b < nb; b += static_cast<int>(blockDim.x))
                    s_keys[b] = float_order_key(sc[b]);
            }
            if (tid < 256)
                hist[tid] = 0;
            __syncthreads();
            auto key_at = [&](int b) -> uint32_t
            {
                if constexpr (Cache)
                    return s_keys[b];
                else
                    return float_order_key(sc[b]);
            };
            auto weight = [&](int b) -> int
            { return b < n_bid ? 4 : static_cast<int>(n_kv - n_bid * 4); };
            __shared__ int s_digit, s_above;
            __shared__ int s_a[512], s_b[512];
            __shared__ int s_warp[16], s_warp2[16];
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8)
            {
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                if (n_bid > 0)
                {
                    for (int b0 = 0; b0 < n_bid; b0 += static_cast<int>(blockDim.x))
                    {
                        const int b = b0 + tid;
                        int digit = 1000 + tid;
                        if (b < n_bid)
                        {
                            const uint32_t k = key_at(b);
                            if ((k & hi_mask) == (prefix & hi_mask))
                                digit = static_cast<int>((k >> shift) & 255u);
                        }
                        const unsigned mask = __match_any_sync(0xffffffffu, digit);
                        if (digit < 256)
                        {
                            const int leader = __ffs(mask) - 1;
                            if ((tid & 31) == leader)
                                atomicAdd(&hist[digit], __popc(mask) * 4);
                        }
                    }
                }
                if (tid == 0)
                {
                    const int w = weight(n_bid);
                    if (w > 0)
                    {
                        const uint32_t k = key_at(static_cast<int>(n_bid));
                        if ((k & hi_mask) == (prefix & hi_mask))
                            atomicAdd(&hist[(k >> shift) & 255], w);
                    }
                }
                __syncthreads();
                {
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int bin = 255 - tid;
                    const int hist_bin = (tid < 256) ? hist[bin] : 0;
                    int hv = hist_bin;
                    const unsigned mask = 0xffffffffu;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1)
                    {
                        const int w = __shfl_up_sync(mask, hv, off);
                        if (lane >= off)
                            hv += w;
                    }
                    if (lane == 31)
                        s_warp[warp] = hv;
                    __syncthreads();
                    if (warp == 0)
                    {
                        int wv = (lane < 16) ? s_warp[lane] : 0;
#pragma unroll
                        for (int off = 1; off < 16; off <<= 1)
                        {
                            const int w = __shfl_up_sync(mask, wv, off);
                            if (lane >= off)
                                wv += w;
                        }
                        if (lane < 16)
                            s_warp[lane] = wv;
                    }
                    if (tid >= 256)
                        hist[tid - 256] = 0;
                    __syncthreads();
                    const int suffix_incl = hv + ((warp == 0) ? 0 : s_warp[warp - 1]);
                    const int suffix_greater = suffix_incl - hist_bin;
                    if (tid < 256 && above + suffix_incl >= static_cast<int>(width) &&
                        above + suffix_greater < static_cast<int>(width))
                    {
                        s_digit = bin;
                        s_above = above + suffix_greater;
                    }
                }
                __syncthreads();
                prefix |= static_cast<uint32_t>(s_digit) << shift;
                above = s_above;
            }
            const uint32_t thr = prefix;
            const int eq_budget = static_cast<int>(width) - above;
            const int per = (nb + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
            const int b0 = tid * per;
            const int b1 = min(nb, b0 + per);
            int gt = 0, eq = 0;
            for (int b = b0; b < b1; ++b)
            {
                const int w = weight(b);
                if (w == 0)
                    continue;
                const uint32_t k = key_at(b);
                if (k > thr)
                    gt += w;
                else if (k == thr)
                    eq += w;
            }
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const unsigned mask = 0xffffffffu;
            int ga = gt, gb = eq;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                const int wa = __shfl_up_sync(mask, ga, off);
                const int wb = __shfl_up_sync(mask, gb, off);
                if (lane >= off)
                {
                    ga += wa;
                    gb += wb;
                }
            }
            if (lane == 31)
            {
                s_warp[warp] = ga;
                s_warp2[warp] = gb;
            }
            __syncthreads();
            if (warp == 0)
            {
                int wa = (lane < 16) ? s_warp[lane] : 0;
                int wb = (lane < 16) ? s_warp2[lane] : 0;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1)
                {
                    const int ta = __shfl_up_sync(mask, wa, off);
                    const int tb = __shfl_up_sync(mask, wb, off);
                    if (lane >= off)
                    {
                        wa += ta;
                        wb += tb;
                    }
                }
                if (lane < 16)
                {
                    s_warp[lane] = wa;
                    s_warp2[lane] = wb;
                }
            }
            __syncthreads();
            const int base_a = (warp == 0) ? 0 : s_warp[warp - 1];
            const int base_b = (warp == 0) ? 0 : s_warp2[warp - 1];
            s_a[tid] = ga + base_a - gt;
            s_b[tid] = gb + base_b - eq;
            __syncthreads();
            const int eq_before = s_b[tid];
            int my_eq = eq_budget - eq_before;
            if (my_eq < 0)
                my_eq = 0;
            if (my_eq > eq)
                my_eq = eq;
            const int sel = gt + my_eq;
            int sa = sel;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                const int wa = __shfl_up_sync(mask, sa, off);
                if (lane >= off)
                    sa += wa;
            }
            if (lane == 31)
                s_warp[warp] = sa;
            __syncthreads();
            if (warp == 0)
            {
                int wa = (lane < 16) ? s_warp[lane] : 0;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1)
                {
                    const int ta = __shfl_up_sync(mask, wa, off);
                    if (lane >= off)
                        wa += ta;
                }
                if (lane < 16)
                    s_warp[lane] = wa;
            }
            __syncthreads();
            int wpos = sa + ((warp == 0) ? 0 : s_warp[warp - 1]) - sel;
            int eq_left = my_eq;
            for (int b = b0; b < b1; ++b)
            {
                const int w = weight(b);
                if (w == 0)
                    continue;
                const uint32_t k = key_at(b);
                if (k > thr)
                {
                    for (int c = 0; c < w; ++c)
                        out[wpos++] = static_cast<int32_t>(b * 4 + c);
                }
                else if (k == thr)
                {
                    for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                        out[wpos++] = static_cast<int32_t>(b * 4 + c);
                }
            }
        }

        __global__ void qsa_indexer_scores_decode_kernel(
            const float *__restrict__ pooled, const float *__restrict__ dead,
            const float *__restrict__ q_idx, int n_kv, int max_blocks,
            float *__restrict__ scores)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ float qs[512];
            for (int i = tid; i < 512; i += 256)
                qs[i] = q_idx[i];
            __syncthreads();
            const int n_bid = n_kv / 4;
            const int nb = n_bid + 1;
            const int b0 = static_cast<int>(blockIdx.x) * 8;
            float4 q4[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                q4[h] = *reinterpret_cast<const float4 *>(qs + h * 128 + lane * 4);
            for (int b = b0 + warp; b < b0 + 8 && b < nb; b += 8)
            {
                const float *key = (b == n_bid) ? dead : pooled + static_cast<size_t>(b) * 128;
                float score = qsa_indexer_key_score(key, q4, lane);
                if (lane == 0)
                {
                    if (b == n_bid && (n_kv & 3) != 0)
                        score += 1e9f;
                    scores[b] = score;
                }
            }
            (void)max_blocks;
        }

    } // namespace

    void qsa_indexer_append_batch(const float *raw_key, float *tail, float *dead, float *pooled,
                                  const float *k_norm, int base_pos, int T, int max_cells,
                                  int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_indexer_append_batch");
        if ((base_pos & 3) == 0 && (T & 3) == 0 && base_pos >= 0 &&
            base_pos + T <= max_cells)
            qsa_indexer_append_cells_kernel<<<static_cast<unsigned>(T / 4), 128, 0, stream>>>(
                raw_key, tail, dead, pooled, k_norm, base_pos, T, max_cells);
        else
            qsa_indexer_append_batch_kernel<<<1, 128, 0, stream>>>(raw_key, tail, dead, pooled,
                                                                   k_norm, base_pos, T, max_cells);
        QWEN4_CHECK(cudaGetLastError(), "qsa_indexer_append_batch launch", device);
    }

    void qsa_indexer_q_prep_batch(const float *raw_q, const float *q_norm, int base_pos,
                                  float *q_out, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_indexer_q_prep_batch");
        qsa_indexer_q_prep_batch_kernel<<<dim3(4, T), 128, 0, stream>>>(raw_q, q_norm, base_pos,
                                                                        q_out, T);
        QWEN4_CHECK(cudaGetLastError(), "qsa_indexer_q_prep_batch launch", device);
    }

    void qsa_indexer_scores_batch(const float *pooled, const float *dead, const float *q_idx,
                                  int base_pos, int max_blocks, float *scores, int T, int device,
                                  cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_indexer_scores_batch");
        qsa_indexer_scores_l16_kernel<4><<<(T + 3) / 4, 256, 0, stream>>>(
            pooled, dead, q_idx, base_pos, max_blocks, scores, T);
        QWEN4_CHECK(cudaGetLastError(), "qsa_indexer_scores_batch launch", device);
    }

    void qsa_indexer_topk_batch(const float *scores, int base_pos, int max_blocks, int cap,
                                int32_t *ids, int T, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_indexer_topk_batch");
        const int max_nb = (base_pos + T) / 4 + 2;
        if (max_nb <= 4096)
            qsa_indexer_topk_batch_kernel<true><<<T, 512, 0, stream>>>(
                scores, base_pos, max_blocks, cap, ids, T);
        else
            qsa_indexer_topk_batch_kernel<false><<<T, 512, 0, stream>>>(
                scores, base_pos, max_blocks, cap, ids, T);
        QWEN4_CHECK(cudaGetLastError(), "qsa_indexer_topk_batch launch", device);
    }

    void qsa_indexer_scores_decode(const float *pooled, const float *dead, const float *q_idx,
                                   int n_kv, int max_blocks, float *scores, int device,
                                   cudaStream_t stream)
    {
        DeviceGuard guard(device, "qsa_indexer_scores_decode");
        const int nb = n_kv / 4 + 1;
        const unsigned grid = static_cast<unsigned>((nb + 7) / 8);
        qsa_indexer_scores_decode_kernel<<<grid, 256, 0, stream>>>(pooled, dead, q_idx, n_kv,
                                                                    max_blocks, scores);
        QWEN4_CHECK(cudaGetLastError(), "qsa_indexer_scores_decode launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
