#pragma once

// Qwen4 linear kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void gemv_q8_0(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y, int device,
                       cudaStream_t stream);
    void gemv_q8_0_signal(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y,
                              int32_t *flag, const int32_t *epoch, int32_t *counter, int device,
                              cudaStream_t stream);
    void gemv_q8_0_up_silu(const Q8Packed &w, const float *pre, float *y, int device,
                               cudaStream_t stream);
    void gemv_q8_0_shared_down(const Q8Packed &w, const float *gu, float *y, int device,
                                   cudaStream_t stream);
    void gemv_q4_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                       cudaStream_t stream);
    void gemv_q5_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                       cudaStream_t stream);
    void gemv_q6_k(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                       cudaStream_t stream);
    void gemv_q6_k_padded(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                          cudaStream_t stream);
    void gemv_q6_k_rows_padded(const void *w, const Q81 *xq, float *y, int K, int N, int rows,
                               int device, cudaStream_t stream);
    void gemv_q6_k_rows(const void *w, const Q81 *xq, float *y, int K, int N, int rows,
                            int device, cudaStream_t stream);
    void gemv_kquant(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                         int device, cudaStream_t stream);
    void gemv_kquant_signal(int quant, const void *w, const Q81 *xq, float *y, int K,
                            int N, int device, cudaStream_t stream,
                            int32_t *signal_flag, const int32_t *epoch_dev,
                            int32_t epoch_scalar, int32_t *counter);
    void gemv_f32(const float *w, const float *x, float *y, int K, int N, int device,
                      cudaStream_t stream);
    void gemv_bf16(const uint16_t *w, const float *x, float *y, int K, int N, int device,
                       cudaStream_t stream);
    void gemv_q8_0_batch(const Q8Packed &w, const int8_t *xq, const uint16_t *xd, float *y,
                             int T, int device, cudaStream_t stream);
    void gemm_bf16_pair_decode(const uint16_t *wq, const uint16_t *wk, const float *x,
                               float *yq, float *yk, int K, int Nq, int Nk, int device,
                               cudaStream_t stream);
    void gemm_bf16_batch(const uint16_t *w, const float *x, float *y, int K, int N, int T,
                             int device, cudaStream_t stream);
    void gemv_q8_0_batch_splitk(const Q8Packed &w, const int8_t *xq, const uint16_t *xd,
                                    float *y, float *scratch, int split_k, int T, int device,
                                    cudaStream_t stream);
    void gemv_q8_0_batch_splitk_act_quant(const Q8Packed &w, const int8_t *xq,
                                              const uint16_t *xd, float *raw_out,
                                              float *scratch, int8_t *act_q, uint16_t *act_d,
                                              int raw_stride, int raw_off, int split_k, int T,
                                              int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
