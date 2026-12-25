#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>

namespace lajilao::server
{

    struct ChatMessage
    {
        std::string role;
        std::string content;
    };

    struct GenerationParams
    {
        int max_tokens = 128;
        float temperature = 0.0f;
        float top_p = 1.0f;
        std::vector<std::string> stop;
        bool stream = false;
        bool include_reasoning = true;
    };

    // Escapes "<|" so message content cannot inject special/control tokens.
    std::string escape_special_text(const std::string &text);

    // Renders OpenAI-style chat messages with the Muse-Glimmer control tokens.
    std::string render_chat_prompt(const std::vector<ChatMessage> &messages);
    std::string muse_system_prompt(int strength);
    int parse_reasoning_effort(const nlohmann::json &body);

    // Returns the prefix of `text` before the earliest stop string; sets `stopped`.
    std::string apply_stop_sequence(const std::string &text,
                                    const std::vector<std::string> &stop, bool *stopped);

    // Returns how many leading bytes of `text` are safe to stream now: holds back
    // partial stop-sequence prefixes and incomplete UTF-8 sequences. If a stop
    // string occurs, sets `stopped` and returns the prefix length before it.
    size_t stream_emit_limit(const std::string &text, const std::vector<std::string> &stop,
                             bool *stopped);

    // Extracts the assistant-visible suffix after the "to=user<|message|>" marker.
    std::string extract_chat_visible(const std::string &raw);

    // Splits Muse channel output into private reasoning (to=self) and the
    // user-visible answer/content (to=user, commentary, plain text).
    void split_muse_channels(const std::string &raw, std::string &reasoning,
                             std::string &content);

    // Greedy for temperature <= 0; otherwise temperature + top-p sampling.
    int32_t sample_token(const std::vector<float> &logits, float temperature, float top_p,
                         std::mt19937_64 &rng);

    GenerationParams parse_generation_params(const nlohmann::json &body);
    std::vector<ChatMessage> parse_chat_messages(const nlohmann::json &body);

} // namespace lajilao::server
