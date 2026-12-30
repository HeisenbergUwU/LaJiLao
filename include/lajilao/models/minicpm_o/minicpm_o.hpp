#pragma once

// MiniCPM-o 5.5 Thinker (Qwen3.5-35B-A3B MoE hybrid) inference backend for
// 2x RTX 2080 Ti 22G (sm_75). Loads the official Q4_K_M GGUF and runs greedy
// text generation with a layer split across the two GPUs.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o
{
    class TpEngine;

    struct Options
    {
        std::string model_path;
        int device0 = 0;
        int device1 = 1;
        int num_gpus = 2;
        int context = 4096;
        int split_layer = -1; // -1 = 20 (half/half, used by layer-split fallback)
        bool tensor_parallel = true; // 2 GPUs with P2P: split every layer across both
        // Optional TTS paths for duplex sessions (empty = text-only duplex).
        std::string tts_path;           // MiniCPM-o-5_5-tts-F16.gguf
        std::string tts_projector_path; // MiniCPM-o-5_5-projector-F16.gguf
        std::string token2wav_dir;      // directory with flow_matching/causal_hift gguf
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
        void prefill(const std::vector<int32_t> &tokens, bool want_last_logits = true,
                     const PrefillProgressCallback &on_progress = {});
        int32_t forward_token(int32_t token_id, bool compute_head = true);
        // Feed a raw 2048-d input embedding (e.g. an audio encoder embedding).
        int32_t forward_embedding(const float *embedding, bool compute_head = true);
        std::vector<int32_t> generate(const std::vector<int32_t> &prompt, int max_new);

        int32_t last_argmax() const;
        std::vector<float> copy_last_logits() const;
        // Last final-RMSNorm hidden state (2048 floats) from the head-evaluating step.
        std::vector<float> copy_last_hidden() const;
        int position() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        std::unique_ptr<TpEngine> tp_;
    };
} // namespace lajilao::models::minicpm_o
