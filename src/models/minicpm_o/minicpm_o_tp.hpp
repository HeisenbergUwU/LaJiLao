#pragma once

// Internal 2-rank tensor-parallel engine for MiniCPM-o 5.5 Thinker.
#include "lajilao/models/minicpm_o/minicpm_o.hpp"

namespace lajilao::models::minicpm_o
{
    class TpEngine
    {
    public:
        explicit TpEngine(const Options &options);
        ~TpEngine();
        TpEngine(const TpEngine &) = delete;
        TpEngine &operator=(const TpEngine &) = delete;

        int vocab_size() const;
        int n_layers() const;
        int context() const;
        void reset();
        void prefill(const std::vector<int32_t> &tokens, bool want_last_logits = true,
                     const PrefillProgressCallback &on_progress = {});
        int32_t forward_token(int32_t token_id, bool compute_head = true);
        int32_t forward_embedding(const float *embedding, bool compute_head = true);
        std::vector<int32_t> generate(const std::vector<int32_t> &prompt, int max_new);
        int32_t last_argmax() const;
        std::vector<float> copy_last_logits() const;
        std::vector<float> copy_last_hidden() const;
        int position() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::minicpm_o
