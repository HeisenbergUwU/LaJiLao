// MiniCPM-o 5.5 duplex unit protocol for the Thinker (slot protocol, 1s units).
#include "lajilao/models/minicpm_o/minicpm_o_duplex.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_talker.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_token2wav.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lajilao::models::minicpm_o
{
    namespace
    {
        constexpr int kTokUnitStart = 248094;
        constexpr int kTokUnitEnd = 248095;
        constexpr int kTokListen = 248102;
        constexpr int kTokSpeak = 248103;
        constexpr int kTokChunkEos = 248114;
        constexpr int kTokChunkTtsEos = 248116;
        constexpr int kTokTurnEos = 248143;
        constexpr int kTokUserAudioStart = 248146;
        constexpr int kTokUserAudioEnd = 248147;
        constexpr int kTokAiSpokenStart = 248159;
        constexpr int kTokAiSpokenEnd = 248160;

        int32_t argmax_masked(const std::vector<float> &logits, const std::vector<int32_t> &masked)
        {
            float best = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            for (int32_t i = 0; i < static_cast<int32_t>(logits.size()); ++i)
            {
                bool skip = false;
                for (int32_t m : masked)
                    if (m == i)
                    {
                        skip = true;
                        break;
                    }
                if (skip)
                    continue;
                if (logits[i] > best)
                {
                    best = logits[i];
                    best_i = i;
                }
            }
            return best_i;
        }
    } // namespace

    struct DuplexSession::Impl
    {
        Options model_options;
        std::unique_ptr<Model> model;
        std::unique_ptr<Tokenizer> tokenizer;
        std::unique_ptr<AudioFrontend> audio_frontend;
        std::unique_ptr<Talker> talker;
        std::unique_ptr<Token2Wav> token2wav;
        bool current_turn_ended = true;
        int unit_index = 0;

        explicit Impl(const Options &opt) : model_options(opt)
        {
            model = std::make_unique<Model>(model_options);
            tokenizer =
                std::make_unique<Tokenizer>(Tokenizer::from_gguf_file(model_options.model_path));
            if (!model_options.tts_path.empty() && !model_options.tts_projector_path.empty())
                talker = std::make_unique<Talker>(model_options.tts_path,
                                                  model_options.tts_projector_path,
                                                  model_options.device0);
            if (!model_options.token2wav_dir.empty())
            {
                token2wav = std::make_unique<Token2Wav>(model_options.token2wav_dir,
                                                        model_options.device0);
                if (!token2wav->reset_voice_cache("default"))
                    throw std::runtime_error("DuplexSession: failed to load token2wav prompt cache");
            }
            reset();
        }

        void feed_token(int32_t token, bool compute_head)
        {
            (void)model->forward_token(token, compute_head);
        }

        void reset()
        {
            model->reset();
            if (audio_frontend)
                audio_frontend->reset();
            if (talker)
                talker->reset();
            if (token2wav)
                token2wav->reset_voice_cache("default");
            current_turn_ended = true;
            unit_index = 0;
            const std::string system =
                "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>";
            for (int32_t id : tokenizer->encode(system, false))
                feed_token(id, false);
        }

        DuplexUnitOutput process_embeddings(const float *embeddings, int n_audio_tokens,
                                            float speak_threshold, int max_speak_tokens)
        {
            DuplexUnitOutput out;
            out.unit_index = unit_index++;

            // <unit> <user_audio_slot> [audio embeddings] </user_audio_slot> <ai_spoken_slot>
            feed_token(kTokUnitStart, false);
            feed_token(kTokUserAudioStart, false);
            for (int i = 0; i < n_audio_tokens; ++i)
                (void)model->forward_embedding(embeddings + static_cast<size_t>(i) * kHidden,
                                               false);
            feed_token(kTokUserAudioEnd, false);
            // logits at <ai_spoken_slot> supervise the listen/speak decision
            feed_token(kTokAiSpokenStart, true);

            const std::vector<float> logits = model->copy_last_logits();
            const float l_listen = logits[kTokListen];
            const float l_speak = logits[kTokSpeak];
            const float mx = std::max(l_listen, l_speak);
            const float e_l = std::exp(l_listen - mx);
            const float e_s = std::exp(l_speak - mx);
            out.p_speak = e_s / (e_l + e_s);

            bool speak = false;
            if (!current_turn_ended)
                speak = true; // locked speak while a turn is open
            else
                speak = out.p_speak > speak_threshold;
            out.is_listen = !speak;

            const int32_t decision = speak ? kTokSpeak : kTokListen;
            int32_t next_logits_token = model->forward_token(decision, true);
            std::vector<int32_t> spoken;
            bool end_of_turn = false;

            if (speak)
            {
                current_turn_ended = false;
                const std::vector<int32_t> forbidden = {
                    kTokListen,      kTokSpeak,      kTokUserAudioStart, kTokUserAudioEnd,
                    kTokAiSpokenStart, kTokAiSpokenEnd, kTokUnitStart, kTokUnitEnd};
                // j=0 was the forced <|speak|> token; next_logits_token is the argmax
                // before j=1 (after feeding <|speak|>).
                for (int j = 1; j < max_speak_tokens; ++j)
                {
                    if (j == max_speak_tokens - 1)
                    {
                        feed_token(kTokChunkEos, false);
                        break;
                    }
                    const std::vector<float> lg = model->copy_last_logits();
                    // chunk_eos presample: greedy argmax before masking
                    int32_t token = argmax_masked(lg, forbidden);
                    if (token == kTokChunkEos)
                    {
                        feed_token(token, false);
                        break;
                    }
                    // mask chunk_eos / chunk_tts_eos too for the text sample
                    std::vector<int32_t> masked = forbidden;
                    masked.push_back(kTokChunkEos);
                    masked.push_back(kTokChunkTtsEos);
                    token = argmax_masked(lg, masked);
                    if (token == kTokTurnEos)
                    {
                        feed_token(token, false);
                        end_of_turn = true;
                        current_turn_ended = true;
                        break;
                    }
                    if (token == kTokChunkTtsEos)
                    {
                        feed_token(token, false);
                        break;
                    }
                    spoken.push_back(token);
                    out.tokens.push_back(token);
                    next_logits_token = model->forward_token(token, true);
                    const std::vector<float> h = model->copy_last_hidden();
                    out.hidden_states.insert(out.hidden_states.end(), h.begin(), h.end());
                    (void)next_logits_token;
                }
            }
            else
            {
                // <|listen|> was already fed above; turn remains in its previous state.
            }
            feed_token(kTokAiSpokenEnd, false);
            feed_token(kTokUnitEnd, false);

            out.spoken_tokens = spoken;
            out.end_of_turn = end_of_turn;
            if (!spoken.empty())
                out.text = tokenizer->decode(spoken, true);
            if (speak && talker)
            {
                const bool is_final = end_of_turn;
                // Official duplex TTS samples (temperature 0.8 / top_p 0.85 / top_k 25);
                // greedy Talker decoding degenerates into repetitive codes.
                out.audio_codes = talker->generate_codes(
                    spoken, out.hidden_states, 26, false, is_final, true);
                if (token2wav)
                {
                    std::vector<int16_t> pcm;
                    if (!token2wav->decode(out.audio_codes, is_final, pcm))
                        throw std::runtime_error("DuplexSession: token2wav decode failed");
                    out.pcm24k = std::move(pcm);
                }
            }
            else if (speak && token2wav)
            {
                // No Talker but a finalized turn still needs to flush pending audio.
                std::vector<int16_t> pcm;
                if (end_of_turn && token2wav->decode({}, true, pcm))
                    out.pcm24k = std::move(pcm);
            }
            return out;
        }
    };

    DuplexSession::DuplexSession(const Options &model_options)
        : impl_(std::make_unique<Impl>(model_options))
    {
    }
    DuplexSession::~DuplexSession() = default;
    void DuplexSession::reset() { impl_->reset(); }
    DuplexUnitOutput DuplexSession::process_audio_embeddings(const float *embeddings,
                                                            int n_audio_tokens,
                                                            float speak_threshold,
                                                            int max_speak_tokens)
    {
        if (n_audio_tokens <= 0)
            throw std::invalid_argument("audio token count must be positive");
        return impl_->process_embeddings(embeddings, n_audio_tokens, speak_threshold,
                                         max_speak_tokens);
    }
    void DuplexSession::set_audio_frontend(std::unique_ptr<AudioFrontend> frontend)
    {
        impl_->audio_frontend = std::move(frontend);
    }
    DuplexUnitOutput DuplexSession::process_pcm16(const int16_t *pcm16, int samples,
                                                  float speak_threshold, int max_speak_tokens)
    {
        if (!impl_->audio_frontend)
            throw std::runtime_error("DuplexSession: no audio frontend configured");
        std::vector<float> emb;
        if (!impl_->audio_frontend->encode_unit(pcm16, samples, emb))
            throw std::runtime_error("DuplexSession: audio encoding failed");
        if (emb.empty() || (emb.size() % kHidden) != 0)
            throw std::runtime_error("DuplexSession: audio encoder returned bad embedding shape");
        return process_audio_embeddings(emb.data(), static_cast<int>(emb.size() / kHidden),
                                        speak_threshold, max_speak_tokens);
    }
    Model &DuplexSession::model() { return *impl_->model; }
    const Tokenizer &DuplexSession::tokenizer() const { return *impl_->tokenizer; }
} // namespace lajilao::models::minicpm_o
