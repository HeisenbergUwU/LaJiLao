#pragma once

// Qwen4 quant kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void quantize_q8_1(const float *x, Q81 *out, int n, int device, cudaStream_t stream);
    void repack_q8_0(const void *raw, int8_t *out_q, uint16_t *out_d, int K, int N, int device,
                         cudaStream_t stream);
    void repack_q8_0_slice(const void *raw, int8_t *out_q, uint16_t *out_d, int N_slice,
                               int K_out, int K_src, int src_block_start, int dst_row_offset,
                               int device, cudaStream_t stream);
    void repack_q8_0_slice2(const void *raw, int8_t *out_q, uint16_t *out_d, int N_slice,
                                int K_out, int K_src, int src1, int src2, int bsplit,
                                int dst_row_offset, int device, cudaStream_t stream);
    void quantize_split_from_f32(const float *x, int8_t *out_q, uint16_t *out_d, int n,
                                     int device, cudaStream_t stream);
    void quantize_f32_q8_0_packed(const float *src, int8_t *out_q, uint16_t *out_d, int K, int N,
                                      int device, cudaStream_t stream);
    void quantize_bf16_q8_0_packed(const uint16_t *src, int8_t *out_q, uint16_t *out_d, int K,
                                   int N, int device, cudaStream_t stream);
    void convert_q6k_to_q4k(const void *src_q6, uint8_t *dst_q4, int K, int N, int device,
                             cudaStream_t stream);
    void repack_q8_0_tc_layout(const int8_t *src_q, const uint16_t *src_d, uint8_t *dst_tc,
                                   int K, int N, int device, cudaStream_t stream);
    void quantize_q8_to_q4k(const int8_t *src_q, const uint16_t *src_d, uint8_t *dst_q4,
                                int K, int N, int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
