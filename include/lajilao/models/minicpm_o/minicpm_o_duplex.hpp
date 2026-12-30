#pragma once

// MiniCPM-o 5.5 duplex session protocol (1-second unit, slot protocol).
// Accepts audio-encoder embeddings (10 x 2048 per unit) or raw PCM via the
// optional AudioEncoder hook, and drives the Thinker listen/speak slots.
#include "lajilao/core/tokenizer.hpp"
#include "lajilao/models/minicpm_o/minicpm_o.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o
{
    struct DuplexUnitOutput
    {
        int unit_index = 0;
        bool is_listen = true;
        bool end_of_turn = false;
        float p_speak = 0.0f;
        std::string text;
        std::vector<int32_t> tokens;
        std::vector<int32_t> spoken_tokens; // non-control tokens in the spoken slot
        // Thinker final-norm hidden state per spoken token (tokens.size() * 2048 floats).
        std::vector<float> hidden_states;
        // Talker audio codes (25Hz) for this unit when TTS is configured.
        std::vector<int32_t> audio_codes;
        // Token2Wav 24 kHz mono PCM16 waveform for this unit (may be empty
        // until enough codes have accumulated for a streaming window).
        std::vector<int16_t> pcm24k;
    };

    class DuplexSession
    {
    public:
        explicit DuplexSession(const Options &model_options);
        ~DuplexSession();
        DuplexSession(const DuplexSession &) = delete;
        DuplexSession &operator=(const DuplexSession &) = delete;

        void reset();

        // Feed 10 audio embeddings (n_audio_tokens x 2048 floats, row-major).
        DuplexUnitOutput process_audio_embeddings(const float *embeddings, int n_audio_tokens,
                                                  float speak_threshold = 0.3f,
                                                  int max_speak_tokens = 20);

        // Optional audio backend hook (from minicpm_o_audio). When set, process_pcm16()
        // converts a 1-second 16k mono PCM16 chunk into embeddings first.
        class AudioFrontend
        {
        public:
            virtual ~AudioFrontend() = default;
            virtual bool encode_unit(const int16_t *pcm16, int samples,
                                     std::vector<float> &out_embeddings) = 0;
            virtual void reset() = 0;
        };
        void set_audio_frontend(std::unique_ptr<AudioFrontend> frontend);
        DuplexUnitOutput process_pcm16(const int16_t *pcm16, int samples,
                                       float speak_threshold = 0.3f, int max_speak_tokens = 20);

        Model &model();
        const Tokenizer &tokenizer() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::minicpm_o
