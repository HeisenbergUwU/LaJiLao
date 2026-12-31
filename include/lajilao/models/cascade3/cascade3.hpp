#pragma once

// NVIDIA Nemotron-Labs Cascade-3-30B-A3B (GGUF nemotron_h_moe) inference
// backend for 2x RTX 2080 Ti 22G (sm_75). Standalone implementation: 23 Mamba2
// layers + 23 relu^2 MoE layers + 6 NoPE GQA attention layers, Q5_0/Q8_0/Q4_K/
// Q5_K GGUF weights with tensor parallelism across two GPUs (layer-split fallback).
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::cascade3
{
    struct Options
    {
        std::string model_path;
        int device0 = 0;
        int device1 = 1;
        int num_gpus = 2;
        int context = 4096;
        int split_layer = -1; // -1 = 26 (half/half, layer-split fallback)
        bool tensor_parallel = true; // use TP across 2 GPUs when P2P is available
        bool verbose = true;
    };

    using PrefillProgressCallback = std::function<void(int done, int total)>;

    class Model
    {
    public:
        explicit Model(const Options &options);
        ~Model();
        Model(const Model &) = delete;
        Model &operator=(const Model &) = delete;

        int vocab_size() const;
        int n_layers() const;
        int context() const;

        void reset();
        // Restore the longest cached prompt prefix for `tokens` and return its
        // length; the caller prefills only the remaining suffix.
        int prepare_prefix(const std::vector<int32_t> &tokens);
        void prefill(const std::vector<int32_t> &tokens, bool want_last_logits = true,
                     const PrefillProgressCallback &on_progress = {});
        int32_t forward_token(int32_t token_id, bool compute_head = true);
        int32_t forward_embedding(const float *embedding, bool compute_head = true);
        std::vector<int32_t> generate(const std::vector<int32_t> &prompt, int max_new);

        int32_t last_argmax() const;
        int32_t sample_last(float temperature, float top_p, uint64_t seed, int top_k = 0);
        std::vector<float> copy_last_logits() const;
        std::vector<float> copy_last_hidden() const;
        int position() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::cascade3
