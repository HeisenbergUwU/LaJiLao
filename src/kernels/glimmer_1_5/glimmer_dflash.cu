// 优化版 DFlash2 草稿模型 CUDA 内核（conv/selector/attention/embedding，sm_75）。
// CUDA kernels for the optimized DFlash2 drafter (conv/selector/attention/embedding, sm_75).
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"
#include "glimmer_device_common.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>



namespace dflash2::cuda
{
    namespace
    {

        inline void check_launch(const char *what)
        {
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("dflash2 CUDA launch failed in ") + what + ": " +
                                         cudaGetErrorString(err));
        }

        // -----------------------------------------------------------------
        // 2-tap dynamic depthwise convolution, no cross-block taps.
        // -----------------------------------------------------------------
        __global__ void dynamic_conv2_kernel(const float *__restrict__ x,
                                             const float *__restrict__ dyn, int dyn_stride,
                                             const float *__restrict__ base,
                                             const float *__restrict__ resid,
                                             float *__restrict__ out, int rows, int hidden,
                                             int group, int block_len, int side)
        {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= rows * hidden)
                return;
            const int r = idx / hidden;
            const int c = idx - r * hidden;
            const int b = r % block_len;
            const int groups = hidden / group;
            float acc = resid ? resid[idx] : 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o)
            {
                if (b - o < 0)
                    continue;
                const float k =
                    base[(static_cast<size_t>(side * 2 + o) * hidden) + c] +
                    dyn[static_cast<size_t>(r) * dyn_stride +
                        static_cast<size_t>(side * 2 + o) * groups + (c / group)];
                acc = fmaf(k, x[static_cast<size_t>(r - o) * hidden + c], acc);
            }
            out[idx] = acc;
        }

        // -----------------------------------------------------------------
        // Top-k: one block per row, iterative max selection. Deterministic:
        // descending value, ties pick lower column index.
        // -----------------------------------------------------------------
        __global__ void topk_kernel(const float *__restrict__ logits, int vocab, int top_k,
                                    const int32_t *__restrict__ token_ids,
                                    float *__restrict__ out_values,
                                    int32_t *__restrict__ out_tokens)
        {
            constexpr int kThreads = 256;
            __shared__ float s_val[kThreads];
            __shared__ int s_col[kThreads];
            __shared__ int s_sel[32];
            const int row = blockIdx.x;
            const int tid = threadIdx.x;
            const float *row_logits = logits + static_cast<size_t>(row) * vocab;
            for (int k = 0; k < top_k; ++k)
            {
                float best_val = -INFINITY;
                int best_col = 0x7fffffff;
                for (int col = tid; col < vocab; col += kThreads)
                {
                    bool used = false;
                    for (int s = 0; s < k; ++s)
                        if (s_sel[s] == col)
                        {
                            used = true;
                            break;
                        }
                    if (used)
                        continue;
                    const float v = row_logits[col];
                    if (v > best_val || (v == best_val && col < best_col))
                    {
                        best_val = v;
                        best_col = col;
                    }
                }
                s_val[tid] = best_val;
                s_col[tid] = best_col;
                __syncthreads();
                for (int stride = kThreads / 2; stride > 0; stride >>= 1)
                {
                    if (tid < stride)
                    {
                        const float av = s_val[tid];
                        const float bv = s_val[tid + stride];
                        const int ac = s_col[tid];
                        const int bc = s_col[tid + stride];
                        if (bv > av || (bv == av && bc < ac))
                        {
                            s_val[tid] = bv;
                            s_col[tid] = bc;
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0)
                {
                    const int col = s_col[0];
                    s_sel[k] = col;
                    const size_t dst = static_cast<size_t>(row) * top_k + k;
                    out_values[dst] = s_val[0];
                    out_tokens[dst] = token_ids ? token_ids[col] : col;
                }
                __syncthreads();
            }
        }

        // Fast exact top-k (k<=16): one global read pass, per-thread sorted
        // candidates, then k block-wide max/advance steps. Preserves descending
        // value order and lower-column tie-breaking.
        __device__ __forceinline__ bool topk_better(float av, int ac, float bv, int bc)
        {
            return av > bv || (av == bv && ac < bc);
        }

        // Insert (v, col) into a descending-sorted capacity-`cap` list.
        __device__ __forceinline__ void topk_insert(float *lv, int *lc, int cap, float v,
                                                     int col)
        {
            if (!topk_better(v, col, lv[cap - 1], lc[cap - 1]))
                return;
            int pos = cap - 1;
            while (pos > 0 && topk_better(v, col, lv[pos - 1], lc[pos - 1]))
                --pos;
            for (int i = cap - 1; i > pos; --i)
            {
                lv[i] = lv[i - 1];
                lc[i] = lc[i - 1];
            }
            lv[pos] = v;
            lc[pos] = col;
        }

        __device__ __forceinline__ void topk16_scan_range(const float *row_logits, int col_start,
                                                          int col_end, int stride, float *lv,
                                                          int *lc)
        {
            constexpr int kMaxK = 16;
#pragma unroll
            for (int i = 0; i < kMaxK; ++i)
            {
                lv[i] = -INFINITY;
                lc[i] = 0x7fffffff;
            }
            for (int col = col_start; col < col_end; col += stride)
            {
                const float v = __ldg(row_logits + col);
                topk_insert(lv, lc, kMaxK, v, col);
            }
        }

        // One block-wide max selection step over the per-thread sorted lists.
        __device__ __forceinline__ void topk16_select_step(
            float val, int my_col, int lane, int warp, int kWarps, float *s_warp_val,
            int *s_warp_col, float *s_best_val, int *s_best_col)
        {
            int col = my_col;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                const float ov = __shfl_down_sync(0xffffffffu, val, off);
                const int oc = __shfl_down_sync(0xffffffffu, col, off);
                if (topk_better(ov, oc, val, col))
                {
                    val = ov;
                    col = oc;
                }
            }
            if (lane == 0)
            {
                s_warp_val[warp] = val;
                s_warp_col[warp] = col;
            }
            __syncthreads();
            if (warp == 0)
            {
                const bool active = lane < kWarps;
                float wv = active ? s_warp_val[lane] : -INFINITY;
                int wc = active ? s_warp_col[lane] : 0x7fffffff;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int oc = __shfl_down_sync(0xffffffffu, wc, off);
                    if (topk_better(ov, oc, wv, wc))
                    {
                        wv = ov;
                        wc = oc;
                    }
                }
                if (lane == 0)
                {
                    *s_best_val = wv;
                    *s_best_col = wc;
                }
            }
            __syncthreads();
        }

        __global__ void __launch_bounds__(512, 1)
            topk16_kernel(const float *__restrict__ logits, int vocab, int top_k,
                          const int32_t *__restrict__ token_ids,
                          float *__restrict__ out_values,
                          int32_t *__restrict__ out_tokens)
        {
            constexpr int kThreads = 512;
            constexpr int kWarps = kThreads / 32;
            constexpr int kMaxK = 16;
            __shared__ float s_warp_val[kWarps];
            __shared__ int s_warp_col[kWarps];
            __shared__ float s_best_val;
            __shared__ int s_best_col;

            const int row = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *row_logits = logits + static_cast<size_t>(row) * vocab;

            float lv[kMaxK];
            int lc[kMaxK];
            topk16_scan_range(row_logits, tid, vocab, kThreads, lv, lc);

            int ptr = 0;
            for (int s = 0; s < top_k; ++s)
            {
                const float val = (ptr < kMaxK) ? lv[ptr] : -INFINITY;
                const int my_col = (ptr < kMaxK) ? lc[ptr] : 0x7fffffff;
                topk16_select_step(val, my_col, lane, warp, kWarps, s_warp_val, s_warp_col,
                                   &s_best_val, &s_best_col);
                if (my_col == s_best_col)
                    ++ptr;
                if (tid == 0)
                {
                    const int wc = s_best_col;
                    const size_t dst = static_cast<size_t>(row) * top_k + s;
                    out_values[dst] = s_best_val;
                    out_tokens[dst] = token_ids ? token_ids[wc] : wc;
                }
            }
        }

        // Split-vocab top-k for the drafter: 4 blocks per row scan disjoint
        // vocabulary quarters (filling 60+ SMs instead of 15), then one tiny
        // merge block per row combines the 4 sorted top-k lists.
        __device__ float g_topk_part_val[16 * 4 * 16];
        __device__ int g_topk_part_col[16 * 4 * 16];

        __global__ void __launch_bounds__(512, 1)
            topk16_split_kernel(const float *__restrict__ logits, int vocab, int top_k,
                                int rows, int splits)
        {
            constexpr int kThreads = 512;
            constexpr int kWarps = kThreads / 32;
            constexpr int kMaxK = 16;
            __shared__ float s_warp_val[kWarps];
            __shared__ int s_warp_col[kWarps];
            __shared__ float s_best_val;
            __shared__ int s_best_col;
            const int row = static_cast<int>(blockIdx.x);
            const int split = static_cast<int>(blockIdx.y);
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const float *row_logits = logits + static_cast<size_t>(row) * vocab;
            const int col_begin = (vocab * split) / splits;
            const int col_end = (vocab * (split + 1)) / splits;

            float lv[kMaxK];
            int lc[kMaxK];
            topk16_scan_range(row_logits, col_begin + tid, col_end, kThreads, lv, lc);

            int ptr = 0;
            for (int s = 0; s < top_k; ++s)
            {
                const float val = (ptr < kMaxK) ? lv[ptr] : -INFINITY;
                const int my_col = (ptr < kMaxK) ? lc[ptr] : 0x7fffffff;
                topk16_select_step(val, my_col, lane, warp, kWarps, s_warp_val, s_warp_col,
                                   &s_best_val, &s_best_col);
                if (my_col == s_best_col)
                    ++ptr;
                if (tid == 0)
                {
                    const int slot = (row * splits + split) * kMaxK + s;
                    g_topk_part_val[slot] = s_best_val;
                    g_topk_part_col[slot] = s_best_col;
                }
            }
            (void)rows;
        }

        __global__ void topk16_merge_kernel(const int32_t *__restrict__ token_ids,
                                            int32_t *__restrict__ out_tokens,
                                            float *__restrict__ out_values, int top_k,
                                            int splits)
        {
            constexpr int kMaxK = 16;
            const int row = static_cast<int>(blockIdx.x);
            const int total = splits * top_k;
            if (threadIdx.x != 0)
                return;
            float best_v[kMaxK];
            int best_c[kMaxK];
            for (int i = 0; i < top_k; ++i)
            {
                best_v[i] = -INFINITY;
                best_c[i] = 0x7fffffff;
            }
            const int base = row * splits * kMaxK;
            for (int j = 0; j < total; ++j)
            {
                const int split = j / top_k;
                const int kk = j - split * top_k;
                const int slot = base + split * kMaxK + kk;
                const float v = g_topk_part_val[slot];
                const int c = g_topk_part_col[slot];
                if (c == 0x7fffffff)
                    continue;
                if (!topk_better(v, c, best_v[top_k - 1], best_c[top_k - 1]))
                    continue;
                int pos = top_k - 1;
                while (pos > 0 && topk_better(v, c, best_v[pos - 1], best_c[pos - 1]))
                    --pos;
                for (int i = top_k - 1; i > pos; --i)
                {
                    best_v[i] = best_v[i - 1];
                    best_c[i] = best_c[i - 1];
                }
                best_v[pos] = v;
                best_c[pos] = c;
            }
            const size_t dst = static_cast<size_t>(row) * top_k;
            for (int i = 0; i < top_k; ++i)
            {
                out_values[dst + i] = best_v[i];
                out_tokens[dst + i] =
                    token_ids ? token_ids[best_c[i]] : best_c[i];
            }
        }

        __global__ void merge_two_topk_kernel(const int32_t *__restrict__ tok0,
                                              const float *__restrict__ val0, int offset0,
                                              const int32_t *__restrict__ tok1,
                                              const float *__restrict__ val1, int offset1,
                                              int top_k, int32_t *__restrict__ out_tokens,
                                              float *__restrict__ out_values)
        {
            constexpr int kMaxK = 16;
            const int row = static_cast<int>(blockIdx.x);
            if (threadIdx.x != 0)
                return;
            float best_v[kMaxK];
            int best_t[kMaxK];
            for (int i = 0; i < top_k; ++i)
            {
                best_v[i] = -INFINITY;
                best_t[i] = 0x7fffffff;
            }
            const int row_off = row * top_k;
            for (int pass = 0; pass < 2; ++pass)
            {
                const int32_t *tok = (pass == 0) ? tok0 : tok1;
                const float *val = (pass == 0) ? val0 : val1;
                const int off = (pass == 0) ? offset0 : offset1;
                for (int j = 0; j < top_k; ++j)
                {
                    const float v = val[row_off + j];
                    const int t = tok[row_off + j] + off;
                    if (!topk_better(v, t, best_v[top_k - 1], best_t[top_k - 1]))
                        continue;
                    int pos = top_k - 1;
                    while (pos > 0 && topk_better(v, t, best_v[pos - 1], best_t[pos - 1]))
                        --pos;
                    for (int i = top_k - 1; i > pos; --i)
                    {
                        best_v[i] = best_v[i - 1];
                        best_t[i] = best_t[i - 1];
                    }
                    best_v[pos] = v;
                    best_t[pos] = t;
                }
            }
            for (int i = 0; i < top_k; ++i)
            {
                out_values[row_off + i] = best_v[i];
                out_tokens[row_off + i] = best_t[i];
            }
        }

        // -----------------------------------------------------------------
        // Selector lattice transition scores: one block per (draft position,
        // predecessor slot, successor candidate), threads reduce over rank.
        // -----------------------------------------------------------------
        __global__ void selector_walk_kernel(const int32_t *__restrict__ tokens,
                                             const float *__restrict__ scores, int n_draft,
                                             int top_k, int32_t *__restrict__ out_tokens,
                                             int32_t *__restrict__ out_indices,
                                             float *__restrict__ out_probs)
        {
            if (threadIdx.x != 0)
                return;
            int prev = 0;
            for (int d = 0; d < n_draft; ++d)
            {
                const float *row =
                    scores + (static_cast<size_t>(d) * top_k + prev) * top_k;
                const int32_t *tok_row = tokens + static_cast<size_t>(d) * top_k;
                int best = 0;
                float best_val = row[0];
                for (int j = 1; j < top_k; ++j)
                {
                    if (row[j] > best_val ||
                        (row[j] == best_val && tok_row[j] < tok_row[best]))
                    {
                        best_val = row[j];
                        best = j;
                    }
                }
                double z = 0.0;
                for (int j = 0; j < top_k; ++j)
                    z += exp(static_cast<double>(row[j]) - static_cast<double>(best_val));
                out_tokens[d] = tokens[d * top_k + best];
                out_indices[d] = best;
                out_probs[d] = static_cast<float>(1.0 / z);
                prev = best;
            }
        }

        __global__ void gather_cols_kernel(const float *__restrict__ local,
                                           const float *__restrict__ peer,
                                           float *__restrict__ out, int rows, int n_total,
                                           int n_local)
        {
            const int n_peer = n_total - n_local;
            const long long total = static_cast<long long>(rows) * n_total;
            for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x)
            {
                const int r = static_cast<int>(idx / n_total);
                const int c = static_cast<int>(idx - static_cast<long long>(r) * n_total);
                if (c < n_local)
                    out[idx] = local[static_cast<size_t>(r) * n_local + c];
                else
                    out[idx] = peer[static_cast<size_t>(r) * n_peer + (c - n_local)];
            }
        }

    } // namespace

    void gather_cols(const float *d_local, const float *d_peer, float *d_out, int rows,
                     int n_total, int n_local, cudaStream_t stream)
    {
        if (rows <= 0 || n_total <= 0 || n_local <= 0 || n_total < n_local)
            throw std::invalid_argument("dflash2 CUDA gather_cols: invalid dimensions");
        if (!d_local || !d_peer || !d_out)
            throw std::invalid_argument("dflash2 CUDA gather_cols: null pointer");
        const long long total = static_cast<long long>(rows) * n_total;
        const int threads = 256;
        const int blocks = static_cast<int>(
            std::min<long long>((total + threads - 1) / threads, 1024));
        gather_cols_kernel<<<blocks, threads, 0, stream>>>(d_local, d_peer, d_out, rows,
                                                           n_total, n_local);
        check_launch("gather_cols");
    }

    void dynamic_conv2(const float *d_x, const float *d_dyn, int dyn_stride, const float *d_base,
                       const float *d_resid, float *d_out, int rows, int hidden, int group,
                       int block_len, int side, cudaStream_t stream)
    {
        if (rows <= 0 || hidden <= 0 || group <= 0 || block_len <= 0 || rows % block_len != 0 ||
            hidden % group != 0 || (side != 0 && side != 1))
            throw std::invalid_argument("dflash2 CUDA dynamic_conv2: invalid dimensions/side");
        const int groups = hidden / group;
        if (dyn_stride <= 0)
            dyn_stride = 4 * groups;
        if (dyn_stride < 4 * groups)
            throw std::invalid_argument("dflash2 CUDA dynamic_conv2: dyn_stride too small");
        const int n = rows * hidden;
        const int blocks = (n + 255) / 256;
        dynamic_conv2_kernel<<<blocks, 256, 0, stream>>>(
            d_x, d_dyn, dyn_stride, d_base, d_resid, d_out, rows, hidden, group, block_len, side);
        check_launch("dynamic_conv2");
    }

    void topk(const float *d_logits, int vocab, int top_k, const int32_t *d_token_ids, int rows,
              int32_t *d_out_tokens, float *d_out_values, cudaStream_t stream)
    {
        if (rows <= 0 || vocab <= 0 || top_k <= 0 || top_k > 32 || top_k > vocab)
            throw std::invalid_argument("dflash2 CUDA topk: invalid rows/vocab/top_k");
        if (top_k <= 16 && rows <= 16 && vocab >= 4096)
        {
            constexpr int kSplits = 4;
            topk16_split_kernel<<<dim3(rows, kSplits), 512, 0, stream>>>(
                d_logits, vocab, top_k, rows, kSplits);
            topk16_merge_kernel<<<rows, 1, 0, stream>>>(
                d_token_ids, d_out_tokens, d_out_values, top_k, kSplits);
        }
        else if (top_k <= 16)
            topk16_kernel<<<rows, 512, 0, stream>>>(d_logits, vocab, top_k, d_token_ids,
                                                    d_out_values, d_out_tokens);
        else
            topk_kernel<<<rows, 256, 0, stream>>>(d_logits, vocab, top_k, d_token_ids,
                                                  d_out_values, d_out_tokens);
        check_launch("topk");
    }

    void merge_two_topk(const int32_t *tok0, const float *val0, int offset0,
                        const int32_t *tok1, const float *val1, int offset1, int rows,
                        int top_k, int32_t *out_tokens, float *out_values,
                        cudaStream_t stream)
    {
        if (rows <= 0 || top_k <= 0 || top_k > 16)
            throw std::invalid_argument("dflash2 CUDA merge_two_topk: invalid rows/top_k");
        if (!tok0 || !val0 || !tok1 || !val1 || !out_tokens || !out_values)
            throw std::invalid_argument("dflash2 CUDA merge_two_topk: null pointer");
        merge_two_topk_kernel<<<rows, 1, 0, stream>>>(tok0, val0, offset0, tok1, val1, offset1,
                                                      top_k, out_tokens, out_values);
        check_launch("merge_two_topk");
    }

    void walk_selector_lattice(const int32_t *d_tokens, const float *d_scores, int n_draft,
                               int top_k, int32_t *d_out_tokens, int32_t *d_out_indices,
                               float *d_out_probs, cudaStream_t stream)
    {
        if (n_draft <= 0 || top_k <= 0 || top_k > 32)
            throw std::invalid_argument("dflash2 CUDA walk_selector_lattice: invalid dimensions");
        selector_walk_kernel<<<1, 1, 0, stream>>>(d_tokens, d_scores, n_draft, top_k,
                                                   d_out_tokens, d_out_indices, d_out_probs);
        check_launch("walk_selector_lattice");
    }

} // namespace dflash2::cuda



namespace dflash2::draftkern
{
    namespace
    {

        constexpr int kThreads = 256;

        inline void check_launch(const char *what)
        {
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("dflash2 draft CUDA launch failed in ") + what +
                                         ": " + cudaGetErrorString(err));
        }

        using glimmer_dev::decode_k4_scale_min;
        using glimmer_dev::half_bits_to_float;

        __device__ __forceinline__ float q4k_elem(const uint8_t *blk, int e)
        {
            const int j = e >> 5;
            const int l = e & 31;
            int sc = 0, mn = 0;
            decode_k4_scale_min(j, blk + 4, sc, mn);
            const int g = j >> 1;
            const int byte = blk[16 + g * 32 + l];
            const int q = (j & 1) ? (byte >> 4) : (byte & 0x0f);
            const float d = half_bits_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const float dmin = half_bits_to_float(static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
            return d * static_cast<float>(sc) * static_cast<float>(q) -
                   dmin * static_cast<float>(mn);
        }

        // -------------------------------------------------------------
        // Q4_K row dequantization [n_rows][K] (for token embeddings/selector rows).
        // -------------------------------------------------------------
        __global__ void dequant_q4k_rows_kernel(const uint8_t *__restrict__ table,
                                                const int32_t *__restrict__ row_ids,
                                                float *__restrict__ out, int n_rows, int k)
        {
            const int block_in_row = blockIdx.x;
            const int row = blockIdx.y;
            if (row >= n_rows)
                return;
            const int e = threadIdx.x; // 0..255
            const int32_t id = row_ids[row];
            const int64_t blocks_per_row = k / 256;
            const uint8_t *blk =
                table + (static_cast<int64_t>(id) * blocks_per_row + block_in_row) * 144;
            out[static_cast<int64_t>(row) * k + block_in_row * 256 + e] = q4k_elem(blk, e);
        }

        // -------------------------------------------------------------
        // RMSNorm rows [rows][H] (no sqrt(H) scaling).
        // -------------------------------------------------------------
        __global__ void rmsnorm_rows_kernel(const float *__restrict__ x,
                                            const float *__restrict__ w,
                                            float *__restrict__ out, int rows, int hidden,
                                            float eps)
        {
            const int row = blockIdx.x;
            if (row >= rows)
                return;
            __shared__ float red[kThreads];
            const int tid = threadIdx.x;
            const float *xr = x + static_cast<size_t>(row) * hidden;
            float *yr = out + static_cast<size_t>(row) * hidden;
            float sum = 0.0f;
            for (int i = tid; i < hidden; i += kThreads)
            {
                const float v = xr[i];
                sum = fmaf(v, v, sum);
            }
            red[tid] = sum;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    red[tid] += red[tid + stride];
                __syncthreads();
            }
            const float inv = rsqrtf(red[0] / static_cast<float>(hidden) + eps);
            for (int i = tid; i < hidden; i += kThreads)
                yr[i] = xr[i] * inv * w[i];
        }

        __global__ void swiglu_rows_kernel(const float *__restrict__ gate,
                                           const float *__restrict__ up,
                                           float *__restrict__ out, int64_t n)
        {
            const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }

        __global__ void logit_transform_kernel(float *__restrict__ logits, int64_t n, float scale,
                                               float softcap)
        {
            const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            float v = logits[i];
            if (scale != 0.0f)
                v *= scale;
            if (softcap > 0.0f)
                v = softcap * tanhf(v / softcap);
            logits[i] = v;
        }

        // -------------------------------------------------------------
        // Per-head RMSNorm + NEOX RoPE over full head_dim (pairs i, i + hd/2).
        // -------------------------------------------------------------
        __global__ void norm_rope_kernel(const float *__restrict__ in,
                                         const float *__restrict__ gamma,
                                         const double *__restrict__ rope_inv, int rows, int heads,
                                         int hd, int64_t pos0, float eps, float *__restrict__ out)
        {
            const int row = blockIdx.x;
            const int head = blockIdx.y;
            if (row >= rows || head >= heads)
                return;
            const int tid = threadIdx.x; // 0..127
            __shared__ float red[kThreads];
            __shared__ float normed[256];
            const size_t base = (static_cast<size_t>(row) * heads + head) * hd;
            float xv = 0.0f;
            if (tid < hd)
                xv = in[base + tid];
            red[tid] = (tid < hd) ? xv * xv : 0.0f;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    red[tid] += red[tid + stride];
                __syncthreads();
            }
            const float inv = rsqrtf(red[0] / static_cast<float>(hd) + eps);
            if (tid < hd)
                normed[tid] = xv * inv * gamma[tid];
            __syncthreads();
            const int half = hd / 2;
            if (tid < half)
            {
                const int64_t pos = pos0 + row;
                double ang = static_cast<double>(pos) * rope_inv[tid];
                const double two_pi = 6.283185307179586476925286766559;
                ang -= two_pi * rint(ang / two_pi);
                double s_d = 0.0, c_d = 0.0;
                sincos(ang, &s_d, &c_d);
                const float c = static_cast<float>(c_d);
                const float s = static_cast<float>(s_d);
                const float x0 = normed[tid];
                const float x1 = normed[tid + half];
                out[base + tid] = x0 * c - x1 * s;
                out[base + tid + half] = x0 * s + x1 * c;
            }
        }

        // -------------------------------------------------------------
        // Ring write: [rows][kv][hd] -> [kv][ring_cap][hd] at pos % ring_cap.
        // -------------------------------------------------------------
        __global__ void ring_write_k_kernel(const float *__restrict__ k, int rows, int kv_heads,
                                            int hd, int ring_cap, int64_t pos0,
                                            float *__restrict__ ring_k, int32_t *__restrict__ tag)
        {
            const int row = blockIdx.x;
            const int kv = blockIdx.y;
            if (row >= rows || kv >= kv_heads)
                return;
            const int64_t pos = pos0 + row;
            const int slot = static_cast<int>(pos % ring_cap);
            if (kv == 0 && threadIdx.x == 0)
                tag[slot] = static_cast<int32_t>(pos);
            for (int d = threadIdx.x; d < hd; d += blockDim.x)
                ring_k[(static_cast<size_t>(kv) * ring_cap + slot) * hd + d] =
                    k[(static_cast<size_t>(row) * kv_heads + kv) * hd + d];
        }

        __global__ void ring_write_v_kernel(const float *__restrict__ v, int rows, int kv_heads,
                                            int hd, int ring_cap, int64_t pos0,
                                            float *__restrict__ ring_v)
        {
            const int row = blockIdx.x;
            const int kv = blockIdx.y;
            if (row >= rows || kv >= kv_heads)
                return;
            const int64_t pos = pos0 + row;
            const int slot = static_cast<int>(pos % ring_cap);
            for (int d = threadIdx.x; d < hd; d += blockDim.x)
                ring_v[(static_cast<size_t>(kv) * ring_cap + slot) * hd + d] =
                    v[(static_cast<size_t>(row) * kv_heads + kv) * hd + d];
        }

        // -------------------------------------------------------------
        // Non-causal GQA attention: tagged context ring + block rows.
        // One block per (row, q_head), 256 threads = 8 warps.
        // -------------------------------------------------------------
        __global__ void attention_kernel(const float *__restrict__ q,
                                         const float *__restrict__ ring_k,
                                         const float *__restrict__ ring_v,
                                         const int32_t *__restrict__ ring_tag,
                                         const float *__restrict__ block_k,
                                         const float *__restrict__ block_v,
                                         float *__restrict__ out, int rows, int q_heads,
                                         int kv_heads, int hd, int64_t anchor_pos, int window,
                                         int ring_cap, float kq_scale)
        {
            const int row = blockIdx.y;
            const int qh = blockIdx.x;
            if (row >= rows || qh >= q_heads)
                return;
            const int group = q_heads / kv_heads;
            const int kv = qh / group;
            const int tid = threadIdx.x;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int64_t pos = anchor_pos + row;
            // Only committed ring positions inside this row's sliding window
            // can be valid; avoid scanning the whole ring (often most slots are
            // empty early in generation).
            const int64_t key_lo = (pos - window + 1 > 0) ? (pos - window + 1) : 0;
            const int64_t key_hi = (anchor_pos - 1 < pos) ? (anchor_pos - 1) : pos;
            const int n_ring = (key_hi >= key_lo) ? static_cast<int>(key_hi - key_lo + 1) : 0;
            const int total = n_ring + rows;

            extern __shared__ float smem[];
            float *scores = smem;                       // [n_ring + rows]
            float *qsh = scores + ring_cap + rows;      // [hd]
            float *red = qsh + hd;                      // [256]

            const float *qrow = q + (static_cast<size_t>(row) * q_heads + qh) * hd;
            for (int d = tid; d < hd; d += blockDim.x)
                qsh[d] = qrow[d];
            __syncthreads();

            const float *ring_k_kv = ring_k + static_cast<size_t>(kv) * ring_cap * hd;
            for (int idx = warp; idx < n_ring; idx += 8)
            {
                const int64_t key_pos = key_lo + idx;
                const int slot = static_cast<int>(key_pos % ring_cap);
                const bool valid = ring_tag[slot] == static_cast<int32_t>(key_pos);
                float partial = 0.0f;
                if (valid)
                {
                    const float *krow = ring_k_kv + static_cast<size_t>(slot) * hd;
                    for (int d = lane; d < hd; d += 32)
                        partial = fmaf(qsh[d], krow[d], partial);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        partial += __shfl_down_sync(0xffffffffu, partial, off);
                }
                if (lane == 0)
                    scores[idx] = valid ? partial * kq_scale : -INFINITY;
            }
            for (int k = warp; k < rows; k += 8)
            {
                float partial = 0.0f;
                const float *krow = block_k + (static_cast<size_t>(k) * kv_heads + kv) * hd;
                for (int d = lane; d < hd; d += 32)
                    partial = fmaf(qsh[d], krow[d], partial);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    partial += __shfl_down_sync(0xffffffffu, partial, off);
                if (lane == 0)
                    scores[n_ring + k] = partial * kq_scale;
            }
            __syncthreads();

            float lmax = -INFINITY;
            for (int i = tid; i < total; i += blockDim.x)
                lmax = fmaxf(lmax, scores[i]);
            red[tid] = lmax;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    red[tid] = fmaxf(red[tid], red[tid + stride]);
                __syncthreads();
            }
            const float maxv = red[0];
            __syncthreads();

            float lsum = 0.0f;
            for (int i = tid; i < total; i += blockDim.x)
            {
                const float sc = scores[i];
                const float e = (sc > -INFINITY / 2.0f) ? expf(sc - maxv) : 0.0f;
                scores[i] = e;
                lsum += e;
            }
            red[tid] = lsum;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    red[tid] += red[tid + stride];
                __syncthreads();
            }
            const float sumv = red[0];
            __syncthreads();
            if (sumv > 0.0f)
                for (int i = tid; i < total; i += blockDim.x)
                    scores[i] /= sumv;
            __syncthreads();

            const float *ring_v_kv = ring_v + static_cast<size_t>(kv) * ring_cap * hd;
            int slot = (n_ring > 0) ? static_cast<int>(key_lo % ring_cap) : 0;
            for (int d = tid; d < hd; d += blockDim.x)
            {
                float acc = 0.0f;
                int cur = slot;
                for (int idx = 0; idx < n_ring; ++idx)
                {
                    const float p = scores[idx];
                    if (p > 0.0f)
                        acc = fmaf(p, ring_v_kv[static_cast<size_t>(cur) * hd + d], acc);
                    if (++cur == ring_cap)
                        cur = 0;
                }
                for (int k = 0; k < rows; ++k)
                {
                    const float p = scores[n_ring + k];
                    if (p > 0.0f)
                        acc = fmaf(p,
                                   block_v[(static_cast<size_t>(k) * kv_heads + kv) * hd + d],
                                   acc);
                }
                out[(static_cast<size_t>(row) * q_heads + qh) * hd + d] = acc;
            }
        }

        // -------------------------------------------------------------
        // Selector lattice with Q4_K codebook rows.
        // -------------------------------------------------------------
        __global__ void selector_scores_q4k_kernel(
            const float *__restrict__ gate, const int32_t *__restrict__ cand_tokens,
            const float *__restrict__ unary, int32_t anchor_token, int top_k, int rank,
            const uint8_t *__restrict__ pred_cb, const uint8_t *__restrict__ succ_cb,
            float softcap, float *__restrict__ scores)
        {
            __shared__ float red[kThreads];
            const int j = blockIdx.x;
            const int p = blockIdx.y;
            const int d = blockIdx.z;
            const int tid = threadIdx.x;
            const int64_t blocks_per_row = rank / 256;
            const int32_t prev_tok =
                (d == 0) ? anchor_token : cand_tokens[(d - 1) * top_k + p];
            const int32_t tok = cand_tokens[d * top_k + j];
            const uint8_t *pred_row = pred_cb + static_cast<int64_t>(prev_tok) * blocks_per_row * 144;
            const uint8_t *succ_row = succ_cb + static_cast<int64_t>(tok) * blocks_per_row * 144;
            const float *gate_row = gate + static_cast<size_t>(d) * rank;
            float acc = 0.0f;
            for (int r = tid; r < rank; r += blockDim.x)
            {
                const int blk = r >> 8;
                const int e = r & 255;
                const float pv = q4k_elem(pred_row + static_cast<size_t>(blk) * 144, e);
                const float sv = q4k_elem(succ_row + static_cast<size_t>(blk) * 144, e);
                acc = fmaf(sv, pv * gate_row[r], acc);
            }
            red[tid] = acc;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    red[tid] += red[tid + stride];
                __syncthreads();
            }
            if (tid == 0)
            {
                float score = red[0] + unary[d * top_k + j];
                if (softcap > 0.0f)
                    score = softcap * tanhf(score / softcap);
                scores[(static_cast<size_t>(d) * top_k + p) * top_k + j] = score;
            }
        }

    } // namespace

    void dequant_q4k_rows(const uint8_t *d_table, const int32_t *d_row_ids, float *d_out,
                          int n_rows, int k, cudaStream_t stream)
    {
        if (n_rows <= 0 || k <= 0 || k % 256 != 0)
            throw std::invalid_argument("dflash2 dequant_q4k_rows: invalid n_rows/k");
        const dim3 grid(static_cast<unsigned>(k / 256), static_cast<unsigned>(n_rows));
        dequant_q4k_rows_kernel<<<grid, 256, 0, stream>>>(d_table, d_row_ids, d_out, n_rows, k);
        check_launch("dequant_q4k_rows");
    }

    void rmsnorm_rows(const float *d_x, const float *d_w, float *d_out, int rows, int hidden,
                      float eps, cudaStream_t stream)
    {
        if (rows <= 0 || hidden <= 0)
            throw std::invalid_argument("dflash2 rmsnorm_rows: invalid dimensions");
        rmsnorm_rows_kernel<<<rows, kThreads, 0, stream>>>(d_x, d_w, d_out, rows, hidden, eps);
        check_launch("rmsnorm_rows");
    }

    void swiglu_rows(const float *d_gate, const float *d_up, float *d_out, int64_t n,
                     cudaStream_t stream)
    {
        if (n <= 0)
            throw std::invalid_argument("dflash2 swiglu_rows: invalid n");
        const int64_t blocks = (n + kThreads - 1) / kThreads;
        swiglu_rows_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(d_gate, d_up,
                                                                                   d_out, n);
        check_launch("swiglu_rows");
    }

    void logit_transform(float *d_logits, int64_t n, float scale, float softcap,
                         cudaStream_t stream)
    {
        if (n <= 0)
            throw std::invalid_argument("dflash2 logit_transform: invalid n");
        const int64_t blocks = (n + kThreads - 1) / kThreads;
        logit_transform_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            d_logits, n, scale, softcap);
        check_launch("logit_transform");
    }

    void norm_rope(const float *d_in, const float *d_gamma, const double *d_rope_inv,
                   int rows, int heads, int hd, int64_t pos0, float eps, float *d_out,
                   cudaStream_t stream)
    {
        if (rows <= 0 || heads <= 0 || hd <= 0 || hd > 256 || (hd % 2) != 0)
            throw std::invalid_argument("dflash2 norm_rope: invalid dimensions");
        const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(heads));
        norm_rope_kernel<<<grid, kThreads, 0, stream>>>(d_in, d_gamma, d_rope_inv, rows, heads, hd,
                                                        pos0, eps, d_out);
        check_launch("norm_rope");
    }

    void ring_write_k(const float *d_k, int rows, int kv_heads, int hd, int ring_cap,
                      int64_t pos0, float *d_ring_k, int32_t *d_ring_tag, cudaStream_t stream)
    {
        if (rows <= 0 || kv_heads <= 0 || hd <= 0 || ring_cap <= 0)
            throw std::invalid_argument("dflash2 ring_write_k: invalid dimensions");
        const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(kv_heads));
        ring_write_k_kernel<<<grid, kThreads, 0, stream>>>(d_k, rows, kv_heads, hd, ring_cap, pos0,
                                                           d_ring_k, d_ring_tag);
        check_launch("ring_write_k");
    }

    void ring_write_v(const float *d_v, int rows, int kv_heads, int hd, int ring_cap,
                      int64_t pos0, float *d_ring_v, cudaStream_t stream)
    {
        if (rows <= 0 || kv_heads <= 0 || hd <= 0 || ring_cap <= 0)
            throw std::invalid_argument("dflash2 ring_write_v: invalid dimensions");
        const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(kv_heads));
        ring_write_v_kernel<<<grid, kThreads, 0, stream>>>(d_v, rows, kv_heads, hd, ring_cap, pos0,
                                                           d_ring_v);
        check_launch("ring_write_v");
    }

    void attention(const float *d_q, const float *d_ring_k, const float *d_ring_v,
                   const int32_t *d_ring_tag, const float *d_block_k, const float *d_block_v,
                   float *d_out, int rows, int q_heads, int kv_heads, int hd, int64_t anchor_pos,
                   int window, int ring_cap, float kq_scale, cudaStream_t stream)
    {
        if (rows <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 || hd <= 0 ||
            window <= 0 || ring_cap <= 0)
            throw std::invalid_argument("dflash2 attention: invalid dimensions");
        const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(rows));
        const size_t smem_floats = static_cast<size_t>(ring_cap + rows + hd + kThreads);
        const size_t smem_bytes = smem_floats * sizeof(float);
        attention_kernel<<<grid, kThreads, smem_bytes, stream>>>(
            d_q, d_ring_k, d_ring_v, d_ring_tag, d_block_k, d_block_v, d_out, rows, q_heads,
            kv_heads, hd, anchor_pos, window, ring_cap, kq_scale);
        check_launch("attention");
    }

    void selector_scores_q4k(const float *d_gate, const int32_t *d_cand_tokens,
                             const float *d_unary, int32_t anchor_token, int n_draft, int top_k,
                             int rank, const uint8_t *d_pred_cb, const uint8_t *d_succ_cb,
                             float softcap, float *d_scores, cudaStream_t stream)
    {
        if (n_draft <= 0 || top_k <= 0 || top_k > 32 || rank <= 0 || rank % 256 != 0)
            throw std::invalid_argument("dflash2 selector_scores_q4k: invalid dimensions");
        const dim3 grid(static_cast<unsigned>(top_k), static_cast<unsigned>(top_k),
                        static_cast<unsigned>(n_draft));
        selector_scores_q4k_kernel<<<grid, kThreads, 0, stream>>>(
            d_gate, d_cand_tokens, d_unary, anchor_token, top_k, rank, d_pred_cb, d_succ_cb,
            softcap, d_scores);
        check_launch("selector_scores_q4k");
    }

} // namespace dflash2::draftkern