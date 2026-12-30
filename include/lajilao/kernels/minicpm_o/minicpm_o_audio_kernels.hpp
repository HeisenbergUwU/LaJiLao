#pragma once

// Internal sm_75 CUDA implementation for the MiniCPM-o 5.5 audio encoder
// (Whisper-medium encoder + MultiModalProjector). Host code owns the GGUF
// weight slab; the opaque GPU context owns the cuBLAS handle, lazily grown
// FP32 streaming KV cache and scratch buffers.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace lajilao::models::minicpm_o::audio_kernels
{
    constexpr int kMels = 80;
    constexpr int kMelFreqBins = 201; // n_fft / 2 + 1 for n_fft=400
    constexpr int kHidden = 1024;
    constexpr int kHeads = 16;
    constexpr int kHeadDim = 64;
    constexpr int kFfn = 4096;
    constexpr int kOutDim = 2048;
    constexpr int kPoolStep = 5;
    constexpr int kMaxPositions = 1500;
    constexpr float kLayerNormEps = 1e-5f;

    // Pointers into the device weight slab. Matrix weights are F16 in
    // GGUF [out, in] row-major order; biases / norms / positional embedding are
    // F32. All pointers live for the lifetime of the GPU context.
    struct AudioLayerWeights
    {
        const void *q_w = nullptr;
        const void *k_w = nullptr;
        const void *v_w = nullptr;
        const void *out_w = nullptr;
        const void *fc1_w = nullptr;
        const void *fc2_w = nullptr;

        const float *q_b = nullptr;
        const float *v_b = nullptr;
        const float *out_b = nullptr;
        const float *attn_ln_w = nullptr;
        const float *attn_ln_b = nullptr;
        const float *fc1_b = nullptr;
        const float *fc2_b = nullptr;
        const float *mlp_ln_w = nullptr;
        const float *mlp_ln_b = nullptr;
    };

    struct AudioWeights
    {
        int num_layers = 0;
        const AudioLayerWeights *layers = nullptr;

        const void *conv1_w = nullptr;
        const void *conv2_w = nullptr;
        const float *conv1_b = nullptr;
        const float *conv2_b = nullptr;

        const float *pos_emb = nullptr; // [max_positions, hidden]
        const float *ln_post_w = nullptr;
        const float *ln_post_b = nullptr;

        const void *proj1_w = nullptr; // F16 [2048, 1024]
        const void *proj2_w = nullptr; // F16 [2048, 2048]
        const float *proj1_b = nullptr;
        const float *proj2_b = nullptr;
    };

    struct AudioGpuContext;

    // Creates the context on the given explicit device. The weight pointer
    // table is copied (the underlying slab must outlive the context).
    AudioGpuContext *audio_gpu_create(int device, int max_positions, const AudioWeights &weights);
    void audio_gpu_destroy(AudioGpuContext *ctx);
    void audio_gpu_reset(AudioGpuContext *ctx);
    int audio_gpu_position(const AudioGpuContext *ctx);

    // Runs mel [80, T_mel] (host, mel-major) through conv1/conv2, the 24-layer
    // Whisper encoder with streaming KV cache and positional offset equal to the
    // current cache length, final LN, projector and AvgPool1d(5, 5).
    // Writes out_capacity tokens * 2048 floats to out_host and returns the token
    // count (or -1 on unsupported shape). Throws on CUDA/cuBLAS errors.
    int audio_gpu_forward(AudioGpuContext *ctx, const float *mel_host, int T_mel,
                          float *out_host, int out_capacity_tokens);
} // namespace lajilao::models::minicpm_o::audio_kernels
