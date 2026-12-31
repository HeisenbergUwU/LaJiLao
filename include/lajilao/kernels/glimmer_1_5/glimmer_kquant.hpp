#pragma once

// Glimmer 1.5 Q4_K / Q6_K x Q8_1 quantization and DP4A GEMV kernels (sm_75).
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime_api.h>

namespace lajilao::models::glimmer_1_5::kernels
{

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
} // namespace lajilao::models::glimmer_1_5::kernels
