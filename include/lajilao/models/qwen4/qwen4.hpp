#pragma once

// Qwen4-35B-A3B (GGUF architecture qwen4exp) inference backend for sm_75.
// Reads the 40-layer trunk GGUF produced by Strata's qwen4_split_gguf.py plus
// the separate PLE table shard (IQ4_NL), keeping all model weights quantized on
// the two GPUs and the LM head / dense GEMVs on DP4A paths.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::qwen4
{

    struct Options
    {
        std::string model_path; // 40-layer trunk GGUF (e.g. trunk40.gguf)
        std::string ple_path;   // GGUF shard holding per_layer_token_embd.weight
        int device0 = 0;
        int device1 = 1;
        int num_gpus = 2;
        bool tensor_parallel = true; // 2 GPUs: split dense/expert work across both
        int context = 4096;
        int split_layer = -1; // -1: half/half; otherwise layers [0, split) on device0
        bool preload_ple = true;
        bool verbose = true;
        std::string mtp_path; // optional mtp-rt sidecar directory (TP path)
        int spec = 7;         // speculative draft depth (MTP/lookup)
        bool lookup = true;   // suffix-lookup speculative drafting (lossless, TP path)
    };

    struct SpecStats
    {
        long rounds = 0;
        long accepted = 0; // accepted draft tokens
        long tried = 0;    // compared draft tokens
        long drafted = 0;  // drafted tokens (including unverified)
        long emitted = 0;
        double decode_seconds = 0.0;
    };

    // Reports prompt tokens processed so far (done/total) during prefill.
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

        // Reset recurrent / KV / PLE history state to position 0.
        void reset();

        // Restore the longest matching cached prompt prefix for `tokens` and return
        // the number of leading tokens already reflected in the model state. The
        // caller should prefill tokens[reused..] next; when reused == tokens.size()
        // the cached last-token head result is restored and no prefill is needed.
        int prepare_prefix(const std::vector<int32_t> &tokens);

        // Process prompt tokens from the current position. When want_last_logits
        // is true the LM head is also evaluated for the last prompt token.
        // Optional on_progress is called after each chunk/token completes.
        void prefill(const std::vector<int32_t> &tokens, bool want_last_logits = true,
                     const PrefillProgressCallback &on_progress = {});

        // Forward one token at the current position. Returns the greedy argmax
        // when compute_head is true, otherwise -1. Advances the position.
        int32_t forward_token(int32_t token_id, bool compute_head = true,
                              bool wait_head = true);

        // Greedy generation: resets, prefills prompt, returns generated ids.
        std::vector<int32_t> generate(const std::vector<int32_t> &prompt, int max_new);

        // Greedy speculative generation (MTP when Options::mtp_path is set; otherwise
        // falls back to normal greedy decode). Optionally returns timings/stats.
        std::vector<int32_t> generate_spec(const std::vector<int32_t> &prompt, int max_new,
                                           SpecStats *stats = nullptr,
                                           double *prefill_seconds = nullptr,
                                           double *decode_seconds = nullptr);

        // Whether greedy speculative decode (lookup/MTP) is available for the
        // current sequence state. Requires TP and lookup enabled or primed MTP.
        bool can_spec_decode() const;

        // Continue greedy speculative decode from the current prefill/prefix state,
        // emitting each generated token through on_token (return false to stop).
        void decode_spec_stream(int max_new,
                                const std::function<bool(int32_t)> &on_token,
                                SpecStats *stats = nullptr);

        // Greedy argmax from the last head-evaluating step (prefill or forward_token).
        int32_t last_argmax() const;

        // Sample from the last head logits entirely on GPU (Gumbel-max draw with
        // optional top-p rejection); temperature <= 0 falls back to last_argmax().
        int32_t sample_last(float temperature, float top_p, uint64_t seed, int top_k = 0);

        // Last LM-head logits (host copy), valid after a head-evaluating step.
        std::vector<float> copy_last_logits() const;

        // Current sequence position / number of processed tokens.
        int position() const;

        // Snapshot of the last token history used by PLE (for diagnostics).
        std::vector<int32_t> history() const;

        // Debug: prefills tokens and writes residual streams [pos][layer 0..40][hc][2048]
        // as raw float32 (layer 0 = input before layer 0, layer l+1 = after layer l).
        void prefill_dump_layers(const std::vector<int32_t> &tokens, const std::string &path);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lajilao::models::qwen4
