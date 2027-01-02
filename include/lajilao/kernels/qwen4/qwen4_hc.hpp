#pragma once

// Qwen4 hc kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void hc_finalize_split(const float *xn, const float *gate, float *x_out, int8_t *x_q,
                               uint16_t *x_d, Q81 *x_q81, int hc, int dim, int device,
                               cudaStream_t stream);
    void hc_write(float *h, const float *y, const float *raw, int hc, int dim, float inv_hc,
                      int device, cudaStream_t stream);
    void hc_update_norm(float *h, const float *local_y, const float *peer_y, const float *raw,
                            const float *next_norm, float *xn_out, int8_t *out_q, uint16_t *out_d,
                            int hc, int dim, float eps, float inv_hc, int device,
                            cudaStream_t stream, const int32_t *peer_flag = nullptr,
                            const int32_t *epoch = nullptr);
    // Fused decode chain: HC allreduce/update/RMSNorm/quant -> HC down GEMV (Q8) ->
    // HC up Q4_K GEMV + finalize. One cooperative launch with grid syncs (decode TP).
    void hc_update_read_fused(float *h, const float *local_y, const float *peer_y,
                              const float *raw, const float *next_norm, float *xn_out,
                              int8_t *out_q, uint16_t *out_d, float *scratch,
                              const Q8Packed &down, const uint8_t *down_q4,
                              const Q8Packed &up, float *lo_raw,
                              float *x_out, int8_t *xq, uint16_t *xd_out, Q81 *xq81, int hc,
                              int dim, float eps, float inv_hc, int device,
                              cudaStream_t stream);
    void hc_update_only(float *h, const float *local_y, const float *peer_y, const float *raw,
                            int hc, int dim, float inv_hc, int device, cudaStream_t stream,
                            const int32_t *peer_flag = nullptr, const int32_t *epoch = nullptr);
    void hc_update_norm_local(float *h, const float *local_y, const float *raw,
                                  const float *next_norm, float *xn_out, int8_t *out_q,
                                  uint16_t *out_d, int hc, int dim, float eps, float inv_hc,
                                  int device, cudaStream_t stream);
    void signal_flag(int32_t *flag, const int32_t *epoch, int device, cudaStream_t stream);
    void hc_up_finalize(const Q8Packed &w, const float *pre, const float *xn, float *x_out,
                            int8_t *xq, uint16_t *xd_out, Q81 *xq81, int dim, int device,
                            cudaStream_t stream);
    void hc_up_finalize_tc_batch(const Q8Packed &w, const int8_t *act_q,
                                 const uint16_t *act_d, const float *h, const float *inv_t,
                                 const float *norm, const float *xn, bool norm_mode,
                                 float *x_out, int8_t *xq, uint16_t *xd_out, Q81 *xq81,
                                 int dim, int T, int device, cudaStream_t stream,
                                 const int8_t *qxn = nullptr, const uint16_t *dxn = nullptr,
                                 bool write_x = true);
    void hc_update_norm_batch(float *h, const float *local_y, const float *peer_y,
                                  const float *raw, const float *next_norm, float *xn_out,
                                  int8_t *out_q, uint16_t *out_d, float *inv_out, int write_xn,
                                  int T, int hc, int dim, float eps, float inv_hc, int raw_stride,
                                  int raw_off, int device, cudaStream_t stream);
    void hc_update_only_batch(float *h, const float *local_y, const float *peer_y,
                                  const float *raw, int T, int hc, int dim, float inv_hc,
                                  int raw_stride, int raw_off, int device, cudaStream_t stream);
    void hc_up_finalize_batch(const Q8Packed &w, const float *pre, int pre_stride,
                                  const float *xn, float *x_out, int8_t *xq, uint16_t *xd_out,
                                  Q81 *xq81, int dim, int T, int device, cudaStream_t stream);
    void hc_up_act_quant_batch(const float *lo_raw, int raw_stride, int8_t *act_q,
                                   uint16_t *act_d, int T, int device, cudaStream_t stream);
    void hc_finalize_batch(const float *pre, const float *xn, float *x_out, int8_t *xq,
                               uint16_t *xd_out, Q81 *xq81, int dim, int T, int device,
                               cudaStream_t stream);
    void hc_finalize_norm_batch(const float *pre, const float *h, const float *inv_t,
                                    const float *norm, float *x_out, int8_t *xq, uint16_t *xd_out,
                                    Q81 *xq81, int dim, int T, int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
