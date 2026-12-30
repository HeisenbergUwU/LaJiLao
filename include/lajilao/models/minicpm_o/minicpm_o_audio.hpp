#pragma once

// MiniCPM-o 5.5 audio input encoder (Whisper-medium encoder + audio projector)
// for sm_75 RTX 2080 Ti. Pure C++17/CUDA with no Python runtime dependency.
//
// Input: mono 16 kHz PCM in 1-second units (built-in streaming KV cache), or
// arbitrary-length offline audio. Output: pooled 2048-dim embeddings in the LLM
// hidden space (1 s -> 100 mel -> 50 Whisper positions -> AvgPool(5) -> 10).
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o
{
    class AudioEncoder
    {
    public:
        // audio_gguf_path: MiniCPM-o-5_5-audio-F16.gguf (Whisper encoder weights,
        // mel filter metadata and audio_projector).
        // projector_gguf_path: optional fallback projector GGUF. The shipped
        // audio GGUF normally contains the audio projector; if its projector
        // tensors are missing or all-zero, linear1/linear2 are loaded from this
        // file. (tts/MiniCPM-o-5_5-projector-F16.gguf is the TTS projector and
        // has incompatible dimensions; it is rejected with a clear error.)
        explicit AudioEncoder(const std::string &audio_gguf_path,
                              const std::string &projector_gguf_path = {},
                              int device = 0);
        ~AudioEncoder();
        AudioEncoder(const AudioEncoder &) = delete;
        AudioEncoder &operator=(const AudioEncoder &) = delete;

        // Streaming 1-second unit (16 kHz mono). num_samples must be in
        // (0, 16000]; shorter input is right-padded with silence to 16000.
        // Updates the streaming Whisper KV cache and writes 10 x 2048 floats
        // (row-major) to out_10x2048. Returns false for invalid input.
        bool encode_unit(const int16_t *pcm16, int num_samples, std::vector<float> &out_10x2048);
        bool encode_unit(const float *pcm32, int num_samples, std::vector<float> &out_10x2048);

        // Offline encoding of 16 kHz mono audio with a fresh KV cache. Returns
        // tokens x 2048 where tokens = ((floor(n/160)+1)/2)/5. For 1 s this is
        // 10 x 2048, identical to the first streaming unit. Leaves streaming
        // state reset.
        bool encode_offline(const int16_t *pcm16, int num_samples, std::vector<float> &out_tokens);
        bool encode_offline(const float *pcm32, int num_samples, std::vector<float> &out_tokens);

        // Clears the streaming KV cache and resets the positional counter.
        void reset();

        int device() const;
        int position() const;
        int layers() const;
        int hidden_dim() const;
        int output_dim() const;
        int pool_step() const;
        int max_positions() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::minicpm_o
