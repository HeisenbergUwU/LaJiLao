#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lajilao::server
{

    // Chat-template wire protocol implemented by a compiled-in C++ renderer.
    // The Jinja template itself is only inspected for feature detection, never
    // interpreted per request.
    enum class ChatTemplateCodec
    {
        Qwen4,
        Glimmer,
        Cascade3,
    };

    const char *chat_template_codec_name(ChatTemplateCodec codec) noexcept;
    std::optional<ChatTemplateCodec> parse_chat_template_codec(std::string_view value) noexcept;
    bool valid_chat_template_codec_setting(std::string_view value) noexcept;
    ChatTemplateCodec chat_template_codec_for_backend(std::string_view backend);
    void require_chat_template_for_backend(ChatTemplateCodec codec, std::string_view backend,
                                           std::string_view model_name = {});

    struct ChatTemplateDetection
    {
        std::optional<ChatTemplateCodec> codec;
        bool ambiguous = false;
        std::vector<std::string> qwen4_features;
        std::vector<std::string> glimmer_features;
        std::vector<std::string> cascade3_features;
    };

    ChatTemplateDetection detect_chat_template(std::string_view source);

    struct ChatTemplateSource
    {
        std::string text;
        std::string location;
    };

    std::optional<ChatTemplateSource> read_chat_template_source(const std::string &model_path);

    struct ResolvedChatTemplate
    {
        ChatTemplateCodec codec = ChatTemplateCodec::Qwen4;
        bool explicit_override = false;
        std::string location;
        std::vector<std::string> matched_features;
    };

    ResolvedChatTemplate resolve_chat_template(const std::string &model_path,
                                               std::string_view explicit_codec,
                                               std::string_view model_name = {});

} // namespace lajilao::server
