#pragma once

// MiniCPM-o 5.5 Talker (speech-token generator) for sm_75 GPUs.
// Loads the F16/F32 TTS GGUF and the semantic projector GGUF, builds the
// Thinker-to-Talker condition (token embedding + L2-normalized projected
// Thinker hidden state), and generates audio codec token ids (25 Hz,
// vocabulary 0..6561 with EOS = 6561).
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lajilao::models::minicpm_o
{
    namespace talker_constants
    {
        constexpr int kLayers = 20;
        constexpr int kHidden = 768;
        constexpr int kLlmDim = 2048;
        constexpr int kFfn = 3072;
        constexpr int kHeads = 12;
        constexpr int kHeadDim = 64;
        constexpr int kTextVocab = 248144;
        constexpr int kAudioVocab = 6562;
        constexpr int kAudioBosTokenId = 248100;
        constexpr int kTextEosTokenId = 248101;
        constexpr int kAudioEosTokenId = kAudioVocab - 1; // 6561
        constexpr int kMaxContext = 4096;
        constexpr float kRmsNormEps = 1e-6f;
        constexpr float kRopeTheta = 10000.0f;
    } // namespace talker_constants

    class Talker
    {
    public:
        // Loads weights from tts_gguf (Talker llama model + emb_text/emb_code/
        // head_code) and projector_gguf (linear1/linear2 weights and biases).
        explicit Talker(const std::string &tts_gguf, const std::string &projector_gguf,
                        int device = 0);
        ~Talker();
        Talker(const Talker &) = delete;
        Talker &operator=(const Talker &) = delete;

        // Clears the Talker KV cache and resets the position counter. The next
        // generate_codes() starts a new speaking turn.
        void reset();

        // Standalone unit generation. Builds the full condition
        //   emb_text(token) + L2norm(projector_semantic(thinker_hidden))
        // followed by text_eos (248101) and audio_bos (248100), clears any
        // prior KV state, and generates up to max_codes-1 audio codes (matching
        // MiniCPMTTS.generate_chunk(max_new_token=max_codes): the final loop
        // iteration is used only to check EOS and its token is not returned).
        // Generation stops on EOS (6561), which is not included in the result.
        std::vector<int32_t> generate_codes(const std::vector<int32_t> &text_tokens,
                                            const std::vector<float> &hidden_2048_per_token,
                                            int max_codes = 26, bool greedy = true);

        // Duplex/streaming variant. Appends the new condition to the existing
        // Talker KV cache (use reset() or pass end_of_turn=true to start a new
        // turn). end_of_turn controls whether text_eos (248101) is appended
        // before audio_bos (248100), and whether EOS is masked for intermediate
        // units (exactly like utils.synthesize_tts_unit / modeling generate_chunk).
        // When end_of_turn is true the KV state is reset after generation.
        std::vector<int32_t> generate_codes(const std::vector<int32_t> &text_tokens,
                                            const std::vector<float> &hidden_2048_per_token,
                                            int max_codes, bool greedy, bool end_of_turn,
                                            bool append_text_eos = true);

        // Low-level streaming state for callers that want to drive the Talker
        // one token at a time. prefill_condition appends the condition rows to
        // the current KV cache and leaves the last hidden state ready for
        // sample_next(). append_audio_code feeds emb_code[code] and advances
        // the KV state by one position.
        void prefill_condition(const std::vector<int32_t> &text_tokens,
                               const std::vector<float> &hidden_2048_per_token,
                               bool end_of_turn = false, bool append_text_eos = true);
        void append_audio_code(int32_t code);
        int32_t sample_next(bool greedy = true, const std::vector<int32_t> &history = {},
                            bool force_no_eos = false);

        // Current number of tokens in the Talker KV cache (= Python
        // tts_text_start_pos within a turn).
        int position() const;
        int device() const;

        // Debug/verification helpers (copy from device to host).
        std::vector<float> last_hidden() const;
        std::vector<float> last_logits() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::minicpm_o
