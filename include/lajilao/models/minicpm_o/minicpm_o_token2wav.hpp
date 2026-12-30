#pragma once

// MiniCPM-o 5.5 Token2Wav (O5) standalone vocoder front-end.
//
// Converts 25 Hz single-codebook speech codes (0..6560) into 24 kHz mono
// PCM16.  The implementation is self-contained C++17/CUDA (sm_75) and does
// not depend on llama.cpp/ggml or Python at runtime.  Weights are read from
// the token2wav GGUF directory (encoder.gguf, flow_matching.gguf,
// flow_extra.gguf, causal_hift.gguf, prompt_cache.gguf).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o
{
    class Token2Wav
    {
    public:
        // token2wav_dir contains encoder.gguf, flow_matching.gguf,
        // flow_extra.gguf, causal_hift.gguf and prompt_cache.gguf.
        explicit Token2Wav(const std::string &token2wav_dir, int device = 0);
        ~Token2Wav();

        Token2Wav(const Token2Wav &) = delete;
        Token2Wav &operator=(const Token2Wav &) = delete;

        // Restore the voice prompt cache.  "default", an empty string, or
        // "prompt_cache" loads <token2wav_dir>/prompt_cache.gguf; an explicit
        // path to another prompt_cache GGUF is also accepted.
        bool reset_voice_cache(const std::string &ref_wav_or_default = "default");

        // Feed speech codes (25 Hz).  Tokens are accumulated and processed in
        // O5 windows (25 useful + 3 lookahead); the final call with flush=true
        // drains the tail and resets the finalized state.
        bool decode(const std::vector<int32_t> &codes, bool flush,
                    std::vector<int16_t> &out_pcm24k);

        int sample_rate() const noexcept { return 24000; }
        bool finalized() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::minicpm_o
