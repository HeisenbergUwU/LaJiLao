#pragma once

// 优化版模型内部接口：融合算子、量化 GEMV/GEMM、批量 attention 与 DFlash2。
// Internal interfaces for the optimized model: fused ops, quantized GEMV/GEMM,
// batched attention, and DFlash2.
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

namespace glimmer_kernels
{
    void f16_to_f32(const void *x_half, float *y, int n, cudaStream_t stream);
    void q4k_dequant_tile(const uint8_t *src, int src_row0, void *dst_half,
                          int k, int rows, cudaStream_t stream);
    void q4k_dequant_tile_dyn(const uint8_t *src, const int32_t *src_row0_dev, void *dst_half,
                              int k, int rows, cudaStream_t stream);
    void unit_rmsnorm_inplace(float *x, int n, float eps, cudaStream_t stream);
    void residual_postnorm(float *res, const float *branch, const float *post_w,
                           int n, float eps, cudaStream_t stream);
    // residual += (branch_a + branch_b) * rsqrt(mean((a+b)^2)+eps) * post_w.
    // branch_b may be null (then same as residual_postnorm).
    void residual_postnorm_add(float *res, const float *branch_a, const float *branch_b,
                               const float *post_w, int n, float eps,
                               cudaStream_t stream);
    // cache_cap == 0: cache indexed by absolute position.
    // cache_cap > 0: ring cache indexed by pos % cache_cap (SWA layers).
    void qk_norm_rope_kv_dyn(float *q, float *k, const float *v,
                             const float *q_norm, const float *k_norm,
                             void *cache_k_half, void *cache_v_half,
                             const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                             float eps, float rope_base, bool use_rope, cudaStream_t stream,
                             int cache_cap = 0);
    void gqa_attention_dyn(const float *q, const void *cache_k_half, const void *cache_v_half,
                           float *out, const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                           int sliding_window, float scale, cudaStream_t stream,
                           int cache_cap = 0);
    // INT8 KV cache variants (_dyn, require head_dim=128): cache_k/cache_v are
    // int8_t [pos][n_kv][head_dim], scales are float [pos][n_kv] indexed by
    // pos * n_kv + kv_head.
    void qk_norm_rope_kv_int8_dyn(float *q, float *k, const float *v,
                                  const float *q_norm, const float *k_norm,
                                  int8_t *cache_k, int8_t *cache_v,
                                  float *cache_k_scale, float *cache_v_scale,
                                  const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope,
                                  cudaStream_t stream, int cache_cap = 0);
    void gqa_attention_int8_dyn(const float *q, const int8_t *cache_k,
                                const int8_t *cache_v, const float *cache_k_scale,
                                const float *cache_v_scale, float *out,
                                const int32_t *pos_dev, int n_head, int n_kv, int head_dim,
                                int sliding_window, float scale, cudaStream_t stream,
                                int cache_cap = 0);
    void add_inplace(float *dst, const float *src, int n, cudaStream_t stream);
} // namespace glimmer_kernels

namespace fused_ops
{

// ---------------------------------------------------------------------------
// Q8_1 activation block layout (standard 36-byte ggml-style block_q8_1):
//
//   offset  size  field
//   0       2     __half d    fp16 scale, d = amax / 127
//   2       2     __half s    fp16 d * sum(qs)
//   4       32    int8_t qs[32]  quantized values in [-127, 127]
//
// sizeof == 36, alignof == 4, qs is 4-byte aligned when the block array itself
// is 4-byte aligned (all device allocations are >= 256-byte aligned and 36 is a
// multiple of 4). Quantization semantics match src/kernels/glimmer_1_5/glimmer_ops.cu.
// ---------------------------------------------------------------------------
struct alignas(4) block_q8_1
{
    __half d;
    __half s;
    int8_t qs[32];
};

static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");
static_assert(alignof(block_q8_1) == 4, "block_q8_1 must be 4-byte aligned");
static_assert(offsetof(block_q8_1, d) == 0, "block_q8_1.d offset");
static_assert(offsetof(block_q8_1, s) == 2, "block_q8_1.s offset");
static_assert(offsetof(block_q8_1, qs) == 4, "block_q8_1.qs offset");

class CudaError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

namespace detail
{
    inline void throw_cuda_error(cudaError_t err, const char *expr, const char *op, int n,
                                 const char *file, int line)
    {
        if (err == cudaSuccess)
            return;
        int dev = -1;
        (void)cudaGetDevice(&dev);
        std::ostringstream msg;
        msg << "CUDA error in " << op << " (device=" << dev << ", n=" << n << ", expr='" << expr
            << "', " << file << ':' << line << "): " << cudaGetErrorString(err);
        throw CudaError(msg.str());
    }
} // namespace detail

#define FUSED_OPS_CUDA_CHECK(expr, op, n)                                                          \
    ::fused_ops::detail::throw_cuda_error((expr), #expr, (op), (n), __FILE__, __LINE__)

// ---------------------------------------------------------------------------
// Standalone Q8_1 quantizer: out must hold n/32 blocks, be 4-byte aligned, and
// must not alias x. n must be a positive multiple of 32.
// ---------------------------------------------------------------------------
void quantize_q8_1(const float *x, block_q8_1 *out, int n, cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused RMSNorm + Q8_1 quantization.
//   y[i] = x[i] * rsqrtf(mean(x^2) + eps) * w[i]
//   out   = q8_1(y)
// No sqrt(hidden) scaling (matches baseline rmsnorm). n must be a positive
// multiple of 32. out must be 4-byte aligned and must not alias x or w.
// ---------------------------------------------------------------------------
void rmsnorm_q8_1(const float *x, const float *w, block_q8_1 *out, int n, float eps,
                  cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused residual add + post-norm + next pre-norm ("sandwich"):
//   inv_post = rsqrtf(mean(branch^2) + eps_post)
//   res_out[i] = res_in[i] + branch[i] * inv_post * post_w[i]
//   inv_pre  = rsqrtf(mean(res_out^2) + eps_pre)
//   pre_out[i] = res_out[i] * inv_pre * pre_w[i]
// Matches baseline residual_postnorm (eps_post) followed by rmsnorm (eps_pre).
// res_out may alias res_in (in-place). pre_out must not alias any input.
// For n*sizeof(float) <= ~48 KiB (default shared-memory budget minus static
// scratch) the updated residual is cached in dynamic shared memory (single
// global read of res_in / single write of res_out); larger n falls back to
// re-reading res_out from global memory inside the same single kernel launch.
// ---------------------------------------------------------------------------
void residual_postnorm_pre_norm(const float *res_in, const float *branch, const float *post_w,
                                const float *pre_w, float *res_out, float *pre_out, int n,
                                float eps_post, float eps_pre, cudaStream_t stream = nullptr);

// Fused TP allreduce-add + residual/postnorm + Q8_1 quantization:
//   b = branch_a + branch_b  (branch_b may be null)
//   res_out = res_in + b * rsqrt(mean(b^2)+eps_post) * post_w
//   q8_out = q8_1(res_out * rsqrt(mean(res_out^2)+eps_pre) * pre_w)
// Replaces add_inplace + residual_postnorm_pre_norm + quantize_q8_1 with one
// launch and keeps the residual in shared memory for the Q8_1 pass.
void residual_postnorm_pre_norm_add_q8_1(const float *res_in, const float *branch_a,
                                         const float *branch_b, const float *post_w,
                                         const float *pre_w, float *res_out,
                                         block_q8_1 *q8_out, int n, float eps_post,
                                         float eps_pre, cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused attention gate + Q8_1 quantization:
//   y[i] = attn_in[i] / (1.0f + expf(-gate[i]))   // attn_in * sigmoid(gate)
//   out  = q8_1(y)
// n must be a positive multiple of 32. out must be 4-byte aligned and must not
// alias inputs.
// ---------------------------------------------------------------------------
void attn_gate_q8_1(const float *attn_in, const float *gate, block_q8_1 *out, int n,
                    cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused SwiGLU + Q8_1 quantization:
//   g = gate[i]
//   y[i] = (g / (1.0f + expf(-g))) * up[i]      // silu(gate) * up
//   out  = q8_1(y)
// n must be a positive multiple of 32. out must be 4-byte aligned and must not
// alias inputs.
// ---------------------------------------------------------------------------
void swiglu_q8_1(const float *gate, const float *up, block_q8_1 *out, int n,
                 cudaStream_t stream = nullptr);

// ---------------------------------------------------------------------------
// Fused softcap/scale + deterministic argmax.
//   v[i] = logits[i] * scale
//   if (softcap > 0) v[i] = softcap * tanhf(v[i] / softcap)
//   if (logits_out != nullptr) logits_out[i] = v[i]   // may alias logits
//   *out_idx = first index of maximum v[i], with smallest-index tie-breaking
//              identical to baseline argmax (v > best || (v == best && i < best_i))
// n must be positive. logits_out may be null (argmax only, source untouched) or
// equal to logits (in-place full logits), or any distinct writable buffer.
// Implementation note: multi-block single-kernel reduction uses per-device
// module scratch reset by the last block, so invocations on the same device
// must be stream-ordered (safe for sequential calls and single-stream CUDA
// graphs; concurrent streams on one device are not safe).
// ---------------------------------------------------------------------------
void softcap_scale_argmax(const float *logits, float *logits_out, int n, float scale,
                          float softcap, int32_t *out_idx, cudaStream_t stream = nullptr);

// Same as above but also writes the winning value to *out_val (used to merge
// the two vocab halves when the output head is split across TP ranks).
void softcap_scale_argmax_val(const float *logits, float *logits_out, int n, float scale,
                              float softcap, float *out_val, int32_t *out_idx,
                              cudaStream_t stream = nullptr);

// Merge two vocab-half argmax results: out_idx[t] = argmax of (val_lo, idx_lo)
// and (val_hi, idx_hi + hi_offset), ties return the smaller global index.
void combine_split_argmax(const float *val_lo, const int32_t *idx_lo, const float *val_hi,
                          const int32_t *idx_hi, int T, int hi_offset, int32_t *out_idx,
                          cudaStream_t stream = nullptr);

// GPU categorical sampling with temperature and nucleus (top-p) truncation on
// softcapped logits. Implements the same distribution as server::sample_token:
//   p_i ∝ exp(logits[i] / temperature), keep smallest set whose cumulative
//   probability >= top_p, then sample from the kept set.
// Uses a single-CTA two-pass threshold search plus Gumbel-max sampling so the
// host never copies the full vocab logits or runs a CPU sort. `seed` makes the
// sample deterministic for a given (logits, seed, params). temperature must be
// > 0 and top_p in (0, 1]. Writes the sampled token id to *out_idx.
void sample_token_gpu(const float *logits, int n, float temperature, float top_p,
                      uint64_t seed, int32_t *out_idx, cudaStream_t stream = nullptr);

} // namespace fused_ops
namespace batch_fused_ops
{
    void rmsnorm_q8_1_batch(const float *x, const float *w, fused_ops::block_q8_1 *out,
                            int T, int n, float eps, cudaStream_t stream = nullptr);

    // res_out may alias res_in; writes Q8_1 pre-norm output for all T rows.
    void residual_postnorm_pre_norm_q8_1_batch(const float *res_in, const float *branch,
                                               const float *post_w, const float *pre_w,
                                               float *res_out, fused_ops::block_q8_1 *q8_out,
                                               int T, int n, float eps_post, float eps_pre,
                                               cudaStream_t stream = nullptr);

    void residual_postnorm_pre_norm_add_q8_1_batch(
        const float *res_in, const float *branch_a, const float *branch_b, const float *post_w,
        const float *pre_w, float *res_out, fused_ops::block_q8_1 *q8_out, int T, int n,
        float eps_post, float eps_pre, cudaStream_t stream = nullptr);

    void attn_gate_q8_1_batch(const float *attn_in, const float *gate,
                              fused_ops::block_q8_1 *out, int T, int n,
                              cudaStream_t stream = nullptr);

    void swiglu_q8_1_batch(const float *gate, const float *up, fused_ops::block_q8_1 *out,
                           int T, int n, cudaStream_t stream = nullptr);

    // res in/out update: res += norm(branch, eps) * post_w
    void residual_postnorm_batch(const float *branch, const float *post_w, float *res,
                                 int T, int n, float eps, cudaStream_t stream = nullptr);

    void residual_postnorm_add_batch(const float *branch_a, const float *branch_b,
                                     const float *post_w, float *res, int T, int n, float eps,
                                     cudaStream_t stream = nullptr);

    void softcap_scale_argmax_batch(const float *logits, float *logits_out, int T, int n,
                                    float scale, float softcap, int32_t *out_idx,
                                    cudaStream_t stream = nullptr);

    void softcap_scale_argmax_batch_val(const float *logits, float *logits_out, int T, int n,
                                        float scale, float softcap, float *out_val,
                                        int32_t *out_idx, cudaStream_t stream = nullptr);
} // namespace batch_fused_ops
// Standalone fused Q4_K x Q8_1 DP4A GEMV for sm_75 (Turing) decode.
//
// Layouts
// -------
// Q4_K block (144 bytes, 16-byte aligned rows):
//   bytes  0.. 1 : half   d      (super-block scale)
//   bytes  2.. 3 : half   dmin   (super-block min)
//   bytes  4..15 : uint8  scales[12]  (6-bit packed scales/mins)
//   bytes 16..143: uint8  qs[128]     (4 groups x 32 bytes, low nibble = even
//                                      sub-block, high nibble = odd sub-block)
//   One block covers 256 weights = 8 sub-blocks of 32 weights.
//
// Q8_1 block (36 bytes, 4-byte aligned, contiguous blocks):
//   bytes  0.. 1 : half   d   (activation scale)
//   bytes  2.. 3 : half   s   (see "Q8_1 s semantics" below)
//   bytes  4..35 : int8_t qs[32]
//
// Q8_1 s semantics
// ----------------
// Two conventions exist in the wild:
//   * Strata (engine/src/glimmer/glimmer_kernels.cuh, k_quantize_q8_1 and the
//     reference glimmer_dp4a_t16.cuh): d = amax/127, qs = round(x/d),
//     s = clamp(sum_i x_i, -65504, 65504) (stored as fp16).
//   * llama.cpp (ggml/src/ggml-quants.c, quantize_row_q8_1_ref):
//     s = fp16(d * sum_i qs_i).
// Our quantizer follows the Strata convention (s = clamped sum of input floats)
// for compatibility with the reference engine and its unit tests.
//
// Both Strata's dp4a_t16 kernel and llama.cpp's vec_dot_q4_K_q8_1_impl_vmmq
// ignore the stored `s` field and recompute sum_i qs_i via DP4A with
// 0x01010101. This GEMV does the same, so the `s` convention does not affect
// numerical results; it only matters to external consumers of the Q8_1 buffer.
// Note that `s` is the sum of the *original float* activation values in Strata,
// not d * sum(qs) as in llama.cpp; do not blindly mix with kernels expecting
// llama.cpp's `s`.
//
// Q4_K x Q8_1 dot product
// -----------------------
// For each 32-weight sub-block sb (scale sc, min mn from scales[12]):
//   w_k  = dp16(d) * sc * q4_k - dp16(dmin) * mn
//   x_k  = dp16(d8) * q8_k
//   dot  = sum_k q4_k * q8_k              (__dp4a)
//   sumx = sum_k q8_k                     (__dp4a with 0x01010101)
//   contribution = (d*sc)*d8*dot - (dmin*mn)*d8*sumx
// Accumulated in FP32 across all sub-blocks/chunks; output is row-major FP32
// y[t * N + row].
//
// Threading / constraints
// -----------------------
// * Compiled only for sm_75 (-DCMAKE_CUDA_ARCHITECTURES=75); uses only
//   DP4A, warp shuffles, and __ldg. No sm_80+ features.
// * K must be a positive multiple of 256.
// * N must be positive and arbitrary (not required to be a multiple of 16).
// * T must be in [1, 16]. Dedicated template instantiations cover T=1 and
//   small-T buckets T<=4, T<=8, T<=16.
// * Every API call takes an explicit device_id and sets the device itself via
//   an RAII guard that restores the caller's previous device on return.
// * Input activations are assumed finite (no NaN/Inf handling). The quantizer
//   uses IEEE round-to-nearest division (__fdiv_rn) rather than Strata's
//   fast-math `div.full.f32`, so its d/s/q may differ by an ulp from Strata's
//   fast-math quantizer; layout and clamping semantics match.




namespace q4k_dp4a
{

    constexpr std::size_t kQ4KBlockBytes = 144;
    constexpr std::size_t kQ81BlockBytes = 36;
    constexpr std::size_t kQ81BlockAlignment = 4;
    constexpr int kQ4KBlockWeights = 256;
    constexpr int kQ81BlockWeights = 32;
    constexpr int kMaxSmallT = 16;

    // Thrown when a CUDA runtime call or kernel launch fails. The message
    // includes the operation, device id, and affected byte size.
    struct CudaError : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    // Quantize `n` FP32 activations (row-major [T, K] flattened; n must be a
    // positive multiple of 32) into contiguous Q8_1 blocks at `out_q8_1`.
    // `out_q8_1` must be 4-byte aligned (36 bytes per 32 elements).
    // Throws std::invalid_argument on bad shapes/pointers/alignment and
    // CudaError on CUDA/launch failures.
    void quantize_f32_to_q8_1(const float *x_f32, void *out_q8_1, std::int64_t n,
                              int device_id, cudaStream_t stream = nullptr);

    // Fused Q4_K [N, K] x Q8_1 [T, K] GEMV producing FP32 [T, N].
    //   weights: 16-byte aligned Q4_K row-major weight buffer
    //            (N * (K/256) * 144 bytes)
    //   x_q8_1 : 4-byte aligned Q8_1 activation buffer
    //            (T * (K/32) * 36 bytes)
    //   y_f32  : 4-byte aligned FP32 output buffer (T * N floats)
    // Throws std::invalid_argument on bad shapes/pointers/alignment and
    // CudaError on CUDA/launch failures.
    void gemv_q4k_q8_1(const void *weights, const void *x_q8_1, float *y_f32,
                       int K, int N, int T, int device_id,
                       cudaStream_t stream = nullptr);
    // Same as gemv_q4k_q8_1 for T=1, with a grid-completion signal for
    // cross-GPU tensor-parallel synchronization (last block raises flag).
    void gemv_q4k_q8_1_signal(const void *weights, const void *x_q8_1, float *y_f32,
                              int K, int N, int device_id, cudaStream_t stream,
                              int32_t *signal_flag, const int32_t *epoch_dev,
                              int32_t epoch_scalar, int32_t *counter);

    // 融合多段 Q4_K x Q8_1 GEMV（单 token）：共享同一份 Q8_1 激活，一次 launch
    // 完成多个输出投影（例如 TP 的 q/k/v/gate 或 ffn gate/up），减少小 kernel
    // 延迟并让 k/v 这类窄投影与其他投影共享 SM 调度。所有段必须共享相同 K。
    // Fused multi-segment Q4_K x Q8_1 GEMV (T=1): one launch for projections
    // sharing the same Q8_1 activation (q/k/v/gate or ffn gate/up), filling SMs
    // and removing tiny-kernel latency for narrow projections. All segments
    // must share K; at most 4 segments.
    struct GemvT1Segment
    {
        const void *weights = nullptr;
        float *y = nullptr;
        int K = 0;
        int N = 0;
    };
    void gemv_q4k_q8_1_multi_t1(const GemvT1Segment *segments, int num_segments,
                                const void *x_q8_1, int device_id,
                                cudaStream_t stream = nullptr);

} // namespace q4k_dp4a
// Q6_K 支持（GGUF type 14），仅保留 DFlash2 使用的多行 DP4A GEMV。
// Q6_K support (GGUF type 14); only the multi-row DP4A GEMV used by DFlash2 is kept.
//
// Layout follows llama.cpp/ggml:
//   block_q6_K: 256 values, 210 bytes = ql[128] + qh[64] + scales[16](int8) + fp16 d
//   block_q8_1:  32 values,  36 bytes = fp16 d + fp16 s + int8 qs[32]
//
// sm_75 only: FP16 conversion and integer DP4A, FP32 accumulation.

namespace q6k
{

constexpr int QK_K = 256;
constexpr int Q6K_BLOCK_BYTES = 210;
constexpr int QK8_1 = 32;
constexpr int Q8_1_BLOCK_BYTES = 36;

#pragma pack(push, 1)
struct Q6KBlock
{
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d; // fp16 bits
};
#pragma pack(pop)
static_assert(sizeof(Q6KBlock) == Q6K_BLOCK_BYTES, "Q6_K block size must be 210 bytes");

struct alignas(4) Q8_1Block
{
    uint16_t d; // fp16 bits
    uint16_t s; // fp16 bits, d * sum(qs)
    int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == Q8_1_BLOCK_BYTES, "Q8_1 block size must be 36 bytes");



std::size_t q6k_row_bytes(int k);

// ---- Packed int8 Q6_K layout (lossless, aligned, faster DP4A GEMV) --------
// Each 256-weight Q6_K block is unpacked into 288 bytes:
//   bytes 0..15  : int8 scales[16]
//   bytes 16..17 : fp16 d (bytes 18..31 padding)
//   bytes 32..287: int8 (q6 - 32) weights in natural order (32-byte aligned)
constexpr int Q6K_PACKED_BLOCK_BYTES = 288;
std::size_t q6k_packed_i8_bytes(int n, int k);
void repack_q6k_to_i8_cuda(const uint8_t *d_src_q6k, uint8_t *d_dst_packed,
                           int n, int k, int device_id = 0,
                           cudaStream_t stream = nullptr);
void gemv_q6k_q8_1_rows_i8_cuda(const uint8_t *d_w_packed, const Q8_1Block *d_x_q8,
                                float *d_y, int n, int k, int rows, int device_id = 0,
                                cudaStream_t stream = nullptr);

// ---- CUDA implementation (sm_75) ------------------------------------------
// Device pointers only. Throws std::runtime_error on invalid arguments or CUDA errors.
// Multi-row GEMV: y[t][n] = dot_q6k_q8_1(W[n, :], x_q8[t][:]), rows in [1,16].
void gemv_q6k_q8_1_rows_cuda(const uint8_t *d_w, const Q8_1Block *d_x_q8, float *d_y,
                             int n, int k, int rows, int device_id = 0,
                             cudaStream_t stream = nullptr);

} // namespace q6k
// Standalone Q4_K / Q6_K x Q8_1 batch GEMM for Turing sm_75.
//
// This module provides a batch GEMM path (prefill / speculative verify) using
// the sm_75-legal INT8 Tensor Core instruction
//     mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
// (SASS: IMMA.8816.S8.S8), emulating m16n8k16 with 2x and m16n8k32 with 4x
// m8n8k16 MMAs when convenient. No sm_80+ features are used: no BF16 math, no
// TF32, no FP8, no cp.async, no TMA, no wgmma, no __reduce_add_sync.
//
// Layouts
// -------
// Q4_K block (144 bytes, 16-byte aligned rows):
//   bytes  0.. 1 : half   d      (super-block scale)
//   bytes  2.. 3 : half   dmin   (super-block min)
//   bytes  4..15 : uint8  scales[12]  (6-bit packed scales/mins)
//   bytes 16..143: uint8  qs[128]     (4 groups x 32 bytes, low nibble = even
//                                      sub-block, high nibble = odd sub-block)
//   One block covers 256 weights = 8 sub-blocks of 32 weights.
//   w[32*j + l] = d * sc[j] * q4 - dmin * mn[j], q4 in [0,15].
//
// Q6_K block (210 bytes, 2-byte aligned rows; 210 % 4 == 2):
//   bytes   0..127 : uint8  ql[128]    low 4 bits of each 6-bit code
//   bytes 128..191 : uint8  qh[64]     high 2 bits of each 6-bit code
//   bytes 192..207 : int8   scales[16] (signed, one per 16 values)
//   bytes 208..209 : half   d
//   w = d * scales[block_scale_index] * (q6 - 32), q6 in [0,63], no min term.
//   Our loader uses 2-byte-safe global loads, so a 2-byte aligned weight base
//   and odd chunk counts (row stride 2 mod 4) are supported.
//
// Q8_1 block (36 bytes, 4-byte aligned, contiguous blocks):
//   bytes  0.. 1 : half   d   (activation scale)
//   bytes  2.. 3 : half   s   (stored sum field, layout-compatible with
//                              see "Q8_1 s semantics")
//   bytes  4..35 : int8_t qs[32]
//
// Q8_1 s semantics
// ----------------
// Q8_1 convention used by this module:
//   * Its quantizer stores Strata's convention: d = amax/127 (clamped finite),
//     qs = clamp(round(x/d), -127, 127), s = fp16(clamp(sum_i x_i)).
//   * Its GEMM kernels IGNORE the stored s field and recompute sum_i qs_i from
//     the int8 bytes via __dp4a(0x01010101, qs_word, sum), identical to the
//     existing q4k_dp4a GEMV. Switching s to llama.cpp's d*sum(qs) would not
//     change our numerical output.
//
// Numerics
// --------
// For Q4_K, per 32-value sub-block j and token t:
//   dot1 = sum_l q4[j,l] * q8[t,j,l]         (exact int32, Tensor Core)
//   dot2 = sum_l q8[t,j,l]                   (dp4a with 0x01010101)
//   contribution = (d*sc[j]) * d8 * dot1 - (dmin*mn[j]) * (d8 * dot2)
// Accumulated in FP32 across all chunks/sub-blocks with fmaf; output is
// row-major FP32 y[t * N + row]. This is the same mathematical expression as
// q4k_dp4a's GEMV; only the FP32 accumulation order differs (sub-blocks are
// reduced across 8 warps at the end).
//
// For Q6_K there is no min term:
//   contribution = d * int8(scales) * d8 * sum_l q6_signed[l] * q8[l]
// with q6_signed in [-32, 31] obtained branchlessly from the 6-bit code.
//
// Threading / constraints
// -----------------------
// * Compiled only for sm_75 (-DCMAKE_CUDA_ARCHITECTURES=75).
// * K must be a positive multiple of 256.
// * N must be positive and arbitrary (not required to be a multiple of 16).
// * T must be positive; T in [1, kMaxT]. Tiles cover BN = 8/16/32/64 tokens
//   with grid.y tiling above 64, so prefill windows up to 128+ work.
// * Q4_K weights must be 16-byte aligned; Q6_K weights must be 2-byte aligned;
//   x_q8_1 and y_f32 must be 4-byte aligned.
// * Every API call takes an explicit device_id and sets/restores the device
//   with an RAII guard. Invalid arguments throw std::invalid_argument; CUDA
//   failures throw tc_gemm::CudaError including op, device id, and byte size.




namespace tc_gemm
{

    constexpr std::size_t kQ4KBlockBytes = 144;
    constexpr std::size_t kQ81BlockBytes = 36;
    constexpr std::size_t kQ81BlockAlignment = 4;
    constexpr int kQ4KBlockWeights = 256;
    constexpr int kQ81BlockWeights = 32;
    constexpr int kMaxT = 4096;

    // Thrown when a CUDA runtime call or kernel launch fails. The message
    // includes the operation, device id, and affected byte size.
    struct CudaError : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    // Batch Q4_K [N, K] x Q8_1 [T, K] GEMM producing FP32 [T, N].
    //   weights: 16-byte aligned Q4_K row-major weight buffer
    //            (N * (K/256) * 144 bytes)
    //   x_q8_1 : 4-byte aligned Q8_1 activation buffer
    //            (T * (K/32) * 36 bytes)
    //   y_f32  : 4-byte aligned FP32 output buffer (T * N floats)
    void gemm_q4k_q8_1(const void *weights, const void *x_q8_1, float *y_f32,
                       int K, int N, int T, int device_id,
                       cudaStream_t stream = nullptr);

    // Fused multi-segment Q4_K x Q8_1 GEMM sharing one activation Q8_1 buffer
    // (e.g. TP q/k/v/gate or ffn gate/up). All segments must share K; at most
    // 4 segments. For T <= 16 and a 16-byte aligned activation it launches a
    // single combined bm32 tile grid; otherwise it falls back to per-segment
    // gemm_q4k_q8_1 calls.
    struct GemmQ4KSegment
    {
        const void *weights = nullptr;
        float *y = nullptr;
        int K = 0;
        int N = 0;
    };
    void gemm_q4k_q8_1_multi(const GemmQ4KSegment *segments, int num_segments,
                             const void *x_q8_1, int T, int device_id,
                             cudaStream_t stream = nullptr);

    // Size in bytes of the MMQ packed activation buffer for shape [T, K]
    // (T in [1, kMaxT], K a positive multiple of 256).
    std::size_t q8_1_mmq_packed_bytes(int K, int T);

    // Pre-pack Q8_1 activation [T, K] into the MMQ shared-tile layout so that
    // several gemm_q4k_q8_1_packed calls can reuse one conversion. `packed` must
    // be 16-byte aligned and at least q8_1_mmq_packed_bytes(K, T) bytes.
    void prepack_q8_1_mmq(const void *x_q8_1, void *packed, int K, int T,
                          int device_id, cudaStream_t stream = nullptr);

    // Batch Q4_K [N, K] x pre-packed Q8_1 [T, K] GEMM producing FP32 [T, N].
    // Requires T in [9, kMaxT] (same MMQ token buckets as gemm_q4k_q8_1).
    // Numerically identical to gemm_q4k_q8_1 with the same activation.
    void gemm_q4k_q8_1_packed(const void *weights, const void *x_packed,
                              float *y_f32, int K, int N, int T, int device_id,
                              cudaStream_t stream = nullptr);


} // namespace tc_gemm
// Batch Glimmer 1.5 attention helpers for Turing sm_75.
//
// Provides batch (T = 1..64+) Q/K per-head RMSNorm + interleaved RoPE + KV cache
// write, plus causal GQA attention over existing history and earlier rows of the
// current batch. All math is FP16 storage / FP32 accumulation (no BF16/TF32/FP8,
// no cp.async/TMA/wgmma/__reduce_add_sync).
//
// Layouts (matching the Glimmer 1.5 baseline):
//   q       : FP32 [T][n_head * head_dim]   (normalized/rotated in place)
//   k       : FP32 [T][n_kv   * head_dim]   (normalized/rotated in place)
//   v       : FP32 [T][n_kv   * head_dim]   (unmodified)
//   q_norm  : FP32 [head_dim]
//   k_norm  : FP32 [head_dim]
//   cache_k : FP16 [pos][n_kv][head_dim]   (or int8, same layout, plus float
//   cache_v : FP16 [pos][n_kv][head_dim]    scales [pos][n_kv], index pos*n_kv+kv_head)
//   out     : FP32 [T][n_head * head_dim]
//   For SWA layers with cache_cap > 0, "pos" is the ring slot pos % cache_cap.
//   INT8 quantization is symmetric per (pos, kv_head): scale = amax/127,
//   q = clamp(round(x*127/amax), -127, 127), dequant = q * scale; requires head_dim > 4.
//
// Semantics:
//   * Per-head RMSNorm over head_dim, no sqrt(head_dim) scaling, eps default 1e-5.
//   * If use_rope: interleaved pairs (2i, 2i+1) with
//       freq = 1 / rope_base^(2i/head_dim),
//       angle = pos * freq (double sin/cos cast to float),
//       x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos.
//   * KV write stores position pos0+i for row i.
//   * Attention query row i is at absolute position pos0+i and attends to cache
//     positions [p0 .. pos0+i] inclusive, where
//       p0 = (sliding_window > 0 && pos0+i+1 > sliding_window)
//              ? pos0+i+1 - sliding_window : 0.
//     This is causal across the batch: row i never sees batch row j > i.
//   * T == 0 is a no-op (returns without launching; pointers may be null).
//   * Current CUDA device must own the tensors and stream. The primary API uses
//     the caller's current device (RAII guard preserves it); the *_on_device
//     overloads take an explicit device id and restore the caller's device.
//   * Invalid arguments throw std::invalid_argument. CUDA/launch failures throw
//     batch_ops::CudaError with operation name, device id, size, code and file/line.




namespace batch_ops
{

    struct CudaError : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    // Per-head RMSNorm + optional interleaved RoPE on Q/K, and K/V FP16 cache
    // write at positions pos0 .. pos0+T-1. Explicit device id (sets/restores current device).
    // cache_cap == 0: absolute position indexing; cache_cap > 0: ring pos % cache_cap.
    void qk_norm_rope_kv_batch_on_device(float *q, float *k, const float *v,
                                         const float *q_norm, const float *k_norm,
                                         void *cache_k, void *cache_v,
                                         int pos0, int T, int n_head, int n_kv, int head_dim,
                                         float eps, float rope_base, bool use_rope,
                                         int device_id, cudaStream_t stream = nullptr,
                                         int cache_cap = 0);

    // INT8 symmetric per-(pos, kv_head) KV cache write (head_dim > 4).
    // cache_k/cache_v are int8_t [pos][n_kv][head_dim]; scales are
    // float [pos][n_kv] indexed by slot * n_kv + kv_head.
    void qk_norm_rope_kv_batch_int8_on_device(float *q, float *k, const float *v,
                                              const float *q_norm, const float *k_norm,
                                              int8_t *cache_k, int8_t *cache_v,
                                              float *cache_k_scale, float *cache_v_scale,
                                              int pos0, int T, int n_head, int n_kv,
                                              int head_dim, float eps, float rope_base,
                                              bool use_rope, int device_id,
                                              cudaStream_t stream = nullptr,
                                              int cache_cap = 0);

    // Causal GQA attention for T new query rows at positions pos0 .. pos0+T-1.
    // q/out are FP32 [T][n_head*head_dim]; cache_k/cache_v are FP16
    // [pos][n_kv][head_dim]. sliding_window <= 0 means full causal attention.
    // If split_workspace is non-null and large enough for the small-batch
    // long-context split-KV path, the GQA-16 attention is split across CTAs.
    void gqa_attention_batch_on_device(const float *q, const void *cache_k,
                                       const void *cache_v, float *out,
                                       int pos0, int T, int n_head, int n_kv, int head_dim,
                                       int sliding_window, float scale,
                                       int device_id, cudaStream_t stream = nullptr,
                                       float *split_workspace = nullptr,
                                       int cache_cap = 0);
    // T=1 TP decode (n_head=16, n_kv=1, head_dim=128, half KV cache) using
    // the tensor-core GQA kernel with arbitrary key splits; pos may be on device.
    void gqa_attention_decode_mma_tp(const float *q, const void *cache_k,
                                     const void *cache_v, const int32_t *pos_dev, int pos,
                                     float *out, int splits, float scale,
                                     float *workspace, int device_id,
                                     cudaStream_t stream = nullptr);
    // Same T=1 TP decode MMA attention, fused with output Q8_1 quantization
    // (out_q8 receives 16*4 = 64 blocks of 36 bytes).
    void gqa_attention_decode_mma_tp_q8(const float *q, const void *cache_k,
                                        const void *cache_v, const int32_t *pos_dev,
                                        int pos, void *out_q8, int splits, float scale,
                                        float *workspace, int device_id,
                                        cudaStream_t stream = nullptr);

    // INT8 KV cache attention variant (same semantics as above).
    void gqa_attention_batch_int8_on_device(const float *q, const int8_t *cache_k,
                                            const int8_t *cache_v,
                                            const float *cache_k_scale,
                                            const float *cache_v_scale, float *out,
                                            int pos0, int T, int n_head, int n_kv,
                                            int head_dim, int sliding_window, float scale,
                                            int device_id, cudaStream_t stream = nullptr,
                                            float *split_workspace = nullptr,
                                            int cache_cap = 0);

} // namespace batch_ops
namespace dflash2::gguf
{

    // Raised when a GGUF file is malformed, truncated, or uses unsupported encodings.
    class Error : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    // GGUF metadata wire kinds (ids match the GGUF specification).
    enum class Kind : uint32_t
    {
        U8 = 0,
        I8 = 1,
        U16 = 2,
        I16 = 3,
        U32 = 4,
        I32 = 5,
        F32 = 6,
        Bool = 7,
        Text = 8,
        List = 9,
        U64 = 10,
        I64 = 11,
        F64 = 12,
    };

    struct QuantInfo
    {
        uint32_t id;
        uint32_t block; // elements per block
        uint32_t bytes; // bytes per block
        const char *name;
    };

    // Returns nullptr for unknown tensor type ids. Q4_K (12) and Q6_K (14) are recognized.
    const QuantInfo *quant_info(uint32_t type) noexcept;
    std::string_view quant_name(uint32_t type) noexcept;
    std::string_view kind_name(Kind kind) noexcept;

    struct TensorInfo
    {
        std::string name;
        std::vector<uint64_t> dims; // dims[0] is the innermost ggml/GGUF dimension.
        uint32_t type = 0;
        uint64_t offset = 0; // relative to Index::payload_offset
        uint64_t num_elements = 0;
        uint64_t num_bytes = 0;
    };

    struct Value
    {
        Kind kind = Kind::U32;
        Kind item_kind = Kind::U32;
        uint64_t raw_u64 = 0;
        int64_t raw_i64 = 0;
        double raw_f64 = 0.0;
        bool raw_bool = false;
        std::string text;
        uint64_t list_count = 0;
        std::vector<int64_t> ints;   // parsed for key-specific numeric lists
        std::vector<uint8_t> bools;  // parsed for key-specific bool lists

        bool numeric() const noexcept;
        bool as_bool() const noexcept;
        int64_t as_i64() const noexcept;
        uint64_t as_u64() const noexcept;
        double as_f64() const noexcept;
    };

    // Read-only, payload-memory-mapped view of a GGUF file. Weight payload bytes are
    // never copied into the host heap; metadata keys are parsed selectively and huge
    // tokenizer lists are skipped in place.
    class Index
    {
    public:
        Index();
        ~Index();
        Index(Index &&) noexcept = default;
        Index &operator=(Index &&) noexcept = default;
        Index(const Index &) = delete;
        Index &operator=(const Index &) = delete;

        const Value *attribute(const std::string &key) const noexcept;
        const TensorInfo *tensor(const std::string &name) const noexcept;
        const std::vector<TensorInfo> &tensors() const noexcept { return tensors_; }
        const std::map<std::string, Value> &attributes() const noexcept { return attributes_; }

        const uint8_t *tensor_data(const TensorInfo &t) const;

        std::string path;
        uint32_t version = 0;
        uint64_t alignment = 32;
        uint64_t payload_offset = 0;
        uint64_t file_size = 0;
        uint64_t vocab_size = 0; // tokenizer.ggml.tokens length when present
        uint64_t tensor_bytes = 0;

    private:
        struct Mapping;
        std::shared_ptr<const Mapping> mapping_;
        std::map<std::string, Value> attributes_;
        std::vector<TensorInfo> tensors_;

        friend Index load_gguf_index(const std::string &path);
    };

    // Parses and validates the GGUF header, selected metadata, and tensor map.
    // Throws gguf::Error with a readable path/offset message on malformed input.
    Index load_gguf_index(const std::string &path);

} // namespace dflash2::gguf
namespace dflash2
{

    struct DFlash2Config
    {
        std::string architecture;
        std::string name;
        int n_layers = 0;
        int n_embd = 0;
        int n_ff = 0;
        int n_head = 0;
        int n_kv_head = 0;
        int head_dim_k = 0;
        int head_dim_v = 0;
        int context_length = 0;
        int block_size = 0; // total rows in one noise block (anchor + drafts)
        int sliding_window = 0;
        int conv_kernel_size = 0;
        int conv_group_size = 0;
        int selector_rank = 0;
        int selector_top_k = 0;
        int vocab_size = 0;
        int mask_token_id = 201818; // tokenizer.ggml.mask_token_id when present
        bool attention_causal = false;
        float rope_freq_base = 0.0f;
        float rms_eps = 0.0f;
        float logit_scale = 1.0f;
        float final_logit_softcapping = 0.0f;
        bool softcap_after_correction = false;
        std::vector<int> target_layers;
        std::vector<bool> sliding_window_pattern;

        int n_target_layers() const { return static_cast<int>(target_layers.size()); }
        int n_embd_inp_enc() const { return n_target_layers() * n_embd; }
        int n_draft_rows() const { return block_size > 0 ? block_size - 1 : 0; }
        int conv_groups() const { return conv_group_size > 0 ? n_embd / conv_group_size : 0; }
        int conv_projected() const { return 2 * conv_kernel_size * conv_groups(); }
    };

    struct LayerTensorMap
    {
        gguf::TensorInfo attn_norm;
        gguf::TensorInfo attn_conv_base;
        gguf::TensorInfo attn_conv_proj;
        gguf::TensorInfo attn_q;
        gguf::TensorInfo attn_k;
        gguf::TensorInfo attn_v;
        gguf::TensorInfo attn_output;
        gguf::TensorInfo attn_q_norm;
        gguf::TensorInfo attn_k_norm;
        gguf::TensorInfo ffn_norm;
        gguf::TensorInfo ffn_conv_base;
        gguf::TensorInfo ffn_conv_proj;
        gguf::TensorInfo ffn_gate;
        gguf::TensorInfo ffn_up;
        gguf::TensorInfo ffn_down;
    };

    struct DFlash2TensorMap
    {
        gguf::TensorInfo enc_output_norm;
        gguf::TensorInfo fc;
        gguf::TensorInfo output_norm;
        gguf::TensorInfo selector_hidden;
        gguf::TensorInfo selector_predecessor;
        gguf::TensorInfo selector_successor;
        std::vector<LayerTensorMap> layers;
        std::map<std::string, int> type_counts;
        size_t mapped_tensors = 0;
        bool has_q4_k = false;
        bool has_q6_k = false;
    };

    struct DFlash2ModelIndex
    {
        gguf::Index gguf;
        DFlash2Config config;
        DFlash2TensorMap tensors;
    };

    // Extracts and validates DFlash2 hyperparameters from GGUF metadata. Throws std::runtime_error
    // with a key-specific message when required metadata is missing or inconsistent.
    DFlash2Config parse_dflash2_config(const gguf::Index &index);

    // Resolves the complete DFlash2 tensor map, validates shapes and quantization types,
    // and rejects unaccounted tensors. Q4_K/Q6_K are recognized and tracked.
    DFlash2TensorMap parse_dflash2_tensor_map(const gguf::Index &index, const DFlash2Config &cfg);

    DFlash2ModelIndex load_dflash2_model_index(const std::string &path);

} // namespace dflash2
namespace dflash2::cuda
{


    // Gather column-split outputs: out[r][0..n_total) = local[r][0..n_local)
    // followed by peer[r][0..n_total-n_local). peer may be a peer-device pointer.
    void gather_cols(const float *d_local, const float *d_peer, float *d_out, int rows,
                     int n_total, int n_local, cudaStream_t stream);

    // Same math/layout as dynamic_conv2_cpu, Turing sm_75 compatible FP32 kernel.
    void dynamic_conv2(const float *d_x, const float *d_dyn, int dyn_stride, const float *d_base,
                       const float *d_resid, float *d_out, int rows, int hidden, int group,
                       int block_len, int side, cudaStream_t stream);

    // Exact top-k matching topk_cpu's semantics (descending value, ties lower column index).
    void topk(const float *d_logits, int vocab, int top_k, const int32_t *d_token_ids, int rows,
              int32_t *d_out_tokens, float *d_out_values, cudaStream_t stream);

    // Merge two top-k lists produced on disjoint vocabulary chunks. Local column
    // indices are mapped to global token ids by adding offset0/offset1; ties
    // pick the smaller global token id. tok0/val0 may live on the launching
    // device while tok1/val1 may live on a peer device (P2P readable).
    void merge_two_topk(const int32_t *tok0, const float *val0, int offset0,
                        const int32_t *tok1, const float *val1, int offset1, int rows,
                        int top_k, int32_t *out_tokens, float *out_values,
                        cudaStream_t stream);


    // Greedy left-to-right walk matching walk_selector_lattice_cpu.
    void walk_selector_lattice(const int32_t *d_tokens, const float *d_scores, int n_draft,
                               int top_k, int32_t *d_out_tokens, int32_t *d_out_indices,
                               float *d_out_probs, cudaStream_t stream);

} // namespace dflash2::cuda
namespace dflash2::draftkern
{

    void dequant_q4k_rows(const uint8_t *d_table, const int32_t *d_row_ids, float *d_out,
                          int n_rows, int k, cudaStream_t stream);

    void rmsnorm_rows(const float *d_x, const float *d_w, float *d_out, int rows, int hidden,
                      float eps, cudaStream_t stream);

    void swiglu_rows(const float *d_gate, const float *d_up, float *d_out, int64_t n,
                     cudaStream_t stream);

    void logit_transform(float *d_logits, int64_t n, float scale, float softcap,
                         cudaStream_t stream);

    // Per-head RMSNorm + NEOX RoPE over full head_dim. Input/output layout [rows][heads][hd].
    void norm_rope(const float *d_in, const float *d_gamma, const double *d_rope_inv,
                   int rows, int heads, int hd, int64_t pos0, float eps, float *d_out,
                   cudaStream_t stream);

    // Copy normalized K/V [rows][kv_heads][hd] into [kv_heads][ring_cap][hd] slots pos % ring_cap.
    void ring_write_k(const float *d_k, int rows, int kv_heads, int hd, int ring_cap,
                      int64_t pos0, float *d_ring_k, int32_t *d_ring_tag, cudaStream_t stream);
    void ring_write_v(const float *d_v, int rows, int kv_heads, int hd, int ring_cap,
                      int64_t pos0, float *d_ring_v, cudaStream_t stream);

    // Non-causal GQA attention over tagged context ring + rows block keys/values.
    // q/out: [rows][q_heads][hd]; block_k/block_v: [rows][kv_heads][hd];
    // ring_k/ring_v: [kv_heads][ring_cap][hd]; ring_tag: [ring_cap].
    void attention(const float *d_q, const float *d_ring_k, const float *d_ring_v,
                   const int32_t *d_ring_tag, const float *d_block_k, const float *d_block_v,
                   float *d_out, int rows, int q_heads, int kv_heads, int hd, int64_t anchor_pos,
                   int window, int ring_cap, float kq_scale, cudaStream_t stream);

    // Selector lattice scores from Q4_K predecessor/successor rows (rank multiple of 256).
    void selector_scores_q4k(const float *d_gate, const int32_t *d_cand_tokens,
                             const float *d_unary, int32_t anchor_token, int n_draft, int top_k,
                             int rank, const uint8_t *d_pred_cb, const uint8_t *d_succ_cb,
                             float softcap, float *d_scores, cudaStream_t stream);

} // namespace dflash2::draftkern
namespace dflash2
{

    struct DFlash2DraftOptions
    {
        int device_id = 0;
        int peer_device_id = -1; // -1: single GPU; else split layer GEMMs across peer when VRAM allows
        int32_t mask_token_id = -1; // -1: use draft GGUF metadata/default (201818)
        int ring_cap = -1;          // -1: sliding_window + block_size (2064 for real model)
        bool override_logit_transform = false;
        float logit_scale = 1.0f;
        float logit_softcap = 0.0f;
        bool softcap_after_correction = false;
    };

    struct DFlash2DraftResult
    {
        std::vector<int32_t> tokens;   // draft token ids for block positions 1..n_draft-1
        std::vector<int32_t> candidate_indices; // selected candidate slots
        std::vector<float> probs;      // selector softmax probability of the selected candidate
    };

    // Full GPU DFlash2 drafter for the real Muse-Glimmer 1.5 sidecar.
    // Weights stay in native Q4_K/Q6_K/F32 format on the target device; only targeted
    // tensors from the target model (token_embd.weight, output.weight) are borrowed or
    // loaded as raw Q4_K tables. No full-model host copy is made (mmap + chunked upload).
    class DFlash2Drafter
    {
    public:
        DFlash2Drafter();
        ~DFlash2Drafter();
        DFlash2Drafter(const DFlash2Drafter &) = delete;
        DFlash2Drafter &operator=(const DFlash2Drafter &) = delete;

        // Load draft GGUF (all 81 DFlash2 tensors) and allocate KV ring/workspace.
        void load_draft_gguf(const std::string &path, const DFlash2DraftOptions &opts = {});

        // Load only target token_embd.weight and output.weight (raw Q4_K [6656,202048])
        // from the target GGUF via mmap + chunked upload. Can be called after load_draft_gguf().
        void load_target_gguf(const std::string &path);

        // Borrow already-loaded target Q4_K tables instead of duplicating them:
        // token_embd on token_embd_device and an output head split into two
        // column chunks (out0 on out0_device, out1 on out1_device). When the
        // second chunk is on a peer device, the draft head and top-k run on both
        // GPUs concurrently and only small partial top-k results are merged.
        void bind_target_tables(const void *token_embd, int token_embd_device,
                                const void *out0, int out0_device, int out0_n,
                                int out0_offset, const void *out1, int out1_device,
                                int out1_n, int out1_offset);

        const DFlash2Config &config() const;
        int device_id() const;
        cudaStream_t stream() const;
        size_t vram_bytes() const;

        // Clear the committed context KV ring and tags.
        void reset();

        // Inject target feature taps for committed tokens at contiguous positions
        // pos0 .. pos0 + n_tokens - 1. d_taps layout: [n_tokens][n_target_layers][n_embd]
        // float32 device buffer (for the real model: [n_tokens][5][6656]).
        void inject_context_device(const float *d_taps, int n_tokens, int64_t pos0,
                                   cudaStream_t stream = nullptr);

        // Run one DFlash2 draft block: row 0 = anchor token at anchor_pos, rows 1..block_size-1
        // = mask token. Uses committed context ring plus block keys/values (non-causal,
        // sliding window). Returns up to block_size-1 greedily walked draft tokens.
        DFlash2DraftResult draft_block(int64_t anchor_pos, int32_t anchor_token,
                                       int n_draft = -1, cudaStream_t stream = nullptr);


    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace dflash2

