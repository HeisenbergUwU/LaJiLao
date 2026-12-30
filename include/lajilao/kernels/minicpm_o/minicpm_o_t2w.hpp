#pragma once

// Internal sm_75 CUDA primitives for the MiniCPM-o 5.5 Token2Wav backend.
// All functions run on the GpuCore's device/stream; host pointers are
// synchronous copies, device pointers are stream-ordered.

#include <cstddef>
#include <cstdint>

namespace lajilao::models::minicpm_o::t2w
{
    class GpuCore;

    GpuCore *gpu_create(int device);
    void gpu_destroy(GpuCore *core);
    void gpu_sync(GpuCore *core);
    int gpu_device(const GpuCore *core);

    void *gpu_alloc(GpuCore *core, size_t bytes);
    void gpu_free(GpuCore *core, void *ptr, size_t bytes);
    void gpu_upload(GpuCore *core, void *dst, const void *src, size_t bytes);
    void gpu_download(GpuCore *core, void *dst, const void *src, size_t bytes);
    void gpu_copy(GpuCore *core, void *dst, const void *src, size_t bytes);
    void gpu_zero(GpuCore *core, void *dst, size_t bytes);

    void gather_rows(GpuCore *core, float *dst, const float *table,
                     const int32_t *ids, int n, int channels);

    // y[rows, N] = x[rows, K] * weight[N, K]^T + bias[N] (bias optional).
    void linear(GpuCore *core, float *y, const float *x, const float *weight,
                const float *bias, int rows, int K, int N);

    int conv1d_out_len(int T, int K, int stride, int dilation, int left, int right);
    // pad_mode: 0 = zero, 1 = reflect (numpy-style, no edge repeat).
    void conv1d(GpuCore *core, float *y, const float *x, const float *weight,
                const float *bias, int T, int Cin, int Cout, int K, int stride,
                int dilation, int left, int right, int pad_mode, int T_out);

    void add_bias_rows(GpuCore *core, float *y, const float *bias, int rows, int cols);
    void add_inplace(GpuCore *core, float *a, const float *b, size_t n);
    void add_scaled_rowvec(GpuCore *core, float *x, const float *delta,
                           const float *gate, int rows, int cols);
    void scale_inplace(GpuCore *core, float *x, float scale, size_t n);
    void modulate_rows(GpuCore *core, float *y, const float *x,
                       const float *shift, const float *scale, int rows, int cols);
    void layernorm_rows(GpuCore *core, float *y, const float *x,
                        const float *weight, const float *bias, int rows, int cols,
                        float eps);
    void l2_normalize(GpuCore *core, float *y, const float *x, int n, float eps);

    void gelu_out(GpuCore *core, float *y, const float *x, size_t n);
    void silu_out(GpuCore *core, float *y, const float *x, size_t n);
    void elu_out(GpuCore *core, float *y, const float *x, size_t n);
    void leaky_relu_out(GpuCore *core, float *y, const float *x, size_t n, float slope);
    void mish_out(GpuCore *core, float *y, const float *x, size_t n);
    void tanh_out(GpuCore *core, float *y, const float *x, size_t n);
    void snake_out(GpuCore *core, float *y, const float *x, const float *alpha,
                   int rows, int cols);
    void upsample_nearest(GpuCore *core, float *y, const float *x, int T, int C, int rate);
    void build_dit_input(GpuCore *core, float *out, const float *x, const float *mu,
                         const float *spk_proj, int T);
    void cfg_update(GpuCore *core, float *x, const float *dphi, int T, float cfg, float dt);

    // Plain multi-head self attention (DiT). q/k/v layout [B, T, H*D],
    // out layout [B, T, H*D]. scale = 1/sqrt(D).
    void attention_plain(GpuCore *core, float *out, const float *q, const float *k,
                         const float *v, int B, int Tq, int Tk, int H, int D);

    // Relative-position attention (Conformer). q [Tq, H*D], k/v [Tk, H*D],
    // p [Tp=2*Tk-1, H*D], pos_bias_u/v [H*D] (for one head: u/v are per head
    // contiguous H*D layout, head h at h*D..h*D+D). out [Tq, H*D].
    void attention_relpos(GpuCore *core, float *out, const float *q, const float *k,
                          const float *v, const float *p, const float *pos_bias_u,
                          const float *pos_bias_v, int Tq, int Tk, int H, int D);

    // Vocoder DSP helpers. tables layout (336 floats):
    // window[16], window_sq[16], nyq[16], cos[9*16], sin[9*16].
    void stft16(GpuCore *core, float *spec_out, const float *source, int Ts, int TT,
                const float *tables);
    // Takes conv_post output [TT,18], runs magnitude/phase + ISTFT window/OLA
    // and produces pcm_len = 4*TT - 4 samples clamped to [-0.99, 0.99].
    void post_istft16(GpuCore *core, float *pcm_out, const float *post_x, int TT,
                      int pcm_len, const float *tables);
} // namespace lajilao::models::minicpm_o::t2w
