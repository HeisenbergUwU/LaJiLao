#include "lajilao/server/chat_template.hpp"

#include "lajilao/core/gguf.hpp"

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace lajilao::server
{
    namespace
    {
        constexpr uint64_t kMaxChatTemplateBytes = 16ull * 1024 * 1024;

        bool contains(std::string_view haystack, std::string_view needle)
        {
            return !needle.empty() && haystack.find(needle) != std::string_view::npos;
        }

        struct Feature
        {
            const char *name;
            const char *needle;
        };

        constexpr Feature kQwen4Features[] = {
            {"<|im_start|>", "<|im_start|>"},
            {"<|im_end|>", "<|im_end|>"},
            {"<think>", "<think>"},
            {"</think>", "</think>"},
            {"Reasoning effort is set to", "Reasoning effort is set to"},
            {"<tool_call>", "<tool_call>"},
        };

        constexpr Feature kGlimmerProtocolFeatures[] = {
            {"<|start|>", "<|start|>"},
            {"<|message|>", "<|message|>"},
            {"<|eot|>", "<|eot|>"},
        };

        constexpr Feature kCascade3Features[] = {
            {"<|im_start|>", "<|im_start|>"},
            {"<|im_end|>", "<|im_end|>"},
            {"<think>", "<think>"},
            {"</think>", "</think>"},
            {"<tools>", "<tools>"},
            {"enable_thinking", "enable_thinking"},
        };

        constexpr Feature kGlimmerSecondaryFeatures[] = {
            {"<|eom|>", "<|eom|>"},
            {"to=self", "to=self"},
            {"to=commentary", "to=commentary"},
            {"to=user", "to=user"},
            {"atem:function_calls", "atem:function_calls"},
            {"atem:invoke", "atem:invoke"},
            {"Reasoning strength", "Reasoning strength"},
            {"tool_output", "tool_output"},
        };

        void collect_features(std::string_view source, const Feature *features,
                              size_t count, std::vector<std::string> &out)
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (contains(source, features[i].needle))
                    out.emplace_back(features[i].name);
            }
        }

        bool has_feature(const std::vector<std::string> &features, std::string_view name)
        {
            for (const auto &feature : features)
                if (feature == name)
                    return true;
            return false;
        }

        std::string model_label(std::string_view model_name, const std::string &model_path)
        {
            if (!model_name.empty())
                return std::string(model_name);
            return model_path.empty() ? std::string("<model>") : model_path;
        }

        std::optional<std::string> read_text_file(const std::filesystem::path &path)
        {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec))
                return std::nullopt;
            const uint64_t size = std::filesystem::file_size(path, ec);
            if (ec)
                return std::nullopt;
            if (size > kMaxChatTemplateBytes)
                throw std::invalid_argument("chat template file is too large (max 16 MiB): " +
                                            path.string());
            if (size == 0)
                return std::string();
            std::ifstream in(path, std::ios::binary);
            if (!in)
                throw std::invalid_argument("cannot read chat template file: " + path.string());
            std::string text(static_cast<size_t>(size), '\0');
            if (!in.read(text.data(), static_cast<std::streamsize>(text.size())))
                throw std::invalid_argument("cannot read chat template file: " + path.string());
            return text;
        }

    } // namespace

    const char *chat_template_codec_name(ChatTemplateCodec codec) noexcept
    {
        switch (codec)
        {
        case ChatTemplateCodec::Qwen4:
            return "qwen4";
        case ChatTemplateCodec::Glimmer:
            return "glimmer";
        case ChatTemplateCodec::Cascade3:
            return "cascade3";
        }
        return "unknown";
    }

    std::optional<ChatTemplateCodec> parse_chat_template_codec(std::string_view value) noexcept
    {
        if (value == "qwen4")
            return ChatTemplateCodec::Qwen4;
        if (value == "glimmer")
            return ChatTemplateCodec::Glimmer;
        if (value == "cascade3")
            return ChatTemplateCodec::Cascade3;
        return std::nullopt;
    }

    bool valid_chat_template_codec_setting(std::string_view value) noexcept
    {
        return value == "auto" || parse_chat_template_codec(value).has_value();
    }

    ChatTemplateCodec chat_template_codec_for_backend(std::string_view backend)
    {
        if (backend == "qwen4")
            return ChatTemplateCodec::Qwen4;
        if (backend == "glimmer")
            return ChatTemplateCodec::Glimmer;
        if (backend == "cascade3")
            return ChatTemplateCodec::Cascade3;
        throw std::invalid_argument("unsupported backend for chat template codec: " +
                                    std::string(backend));
    }

    void require_chat_template_for_backend(ChatTemplateCodec codec, std::string_view backend,
                                           std::string_view model_name)
    {
        const ChatTemplateCodec expected = chat_template_codec_for_backend(backend);
        if (codec == expected)
            return;
        const std::string label = model_name.empty() ? std::string("<model>")
                                                     : std::string(model_name);
        throw std::invalid_argument(
            "model '" + label + "': chat template codec '" +
            chat_template_codec_name(codec) + "' does not match backend '" +
            std::string(backend) + "' (expected '" + chat_template_codec_name(expected) +
            "')");
    }

    ChatTemplateDetection detect_chat_template(std::string_view source)
    {
        ChatTemplateDetection out;
        collect_features(source, kQwen4Features,
                         sizeof(kQwen4Features) / sizeof(kQwen4Features[0]),
                         out.qwen4_features);
        collect_features(source, kGlimmerProtocolFeatures,
                         sizeof(kGlimmerProtocolFeatures) / sizeof(kGlimmerProtocolFeatures[0]),
                         out.glimmer_features);
        collect_features(source, kCascade3Features,
                         sizeof(kCascade3Features) / sizeof(kCascade3Features[0]),
                         out.cascade3_features);
        std::vector<std::string> glimmer_secondary;
        collect_features(source, kGlimmerSecondaryFeatures,
                         sizeof(kGlimmerSecondaryFeatures) /
                             sizeof(kGlimmerSecondaryFeatures[0]),
                         glimmer_secondary);
        for (const auto &feature : glimmer_secondary)
            out.glimmer_features.push_back(feature);

        // Qwen4: ChatML framing plus its reasoning-effort/thinking protocol.
        // Generic ChatML alone is intentionally rejected so it needs an explicit
        // codec override instead of silently using the wrong prompt format.
        const bool qwen4 =
            has_feature(out.qwen4_features, "<|im_start|>") &&
            has_feature(out.qwen4_features, "<|im_end|>") &&
            has_feature(out.qwen4_features, "<think>") &&
            has_feature(out.qwen4_features, "</think>") &&
            has_feature(out.qwen4_features, "Reasoning effort is set to");

        // Glimmer: the <|start|>/<|message|>/<|eot|> channel protocol plus at
        // least two Glimmer-specific channel/tool markers.
        const bool glimmer_protocol =
            has_feature(out.glimmer_features, "<|start|>") &&
            has_feature(out.glimmer_features, "<|message|>") &&
            has_feature(out.glimmer_features, "<|eot|>");
        const bool glimmer = glimmer_protocol && glimmer_secondary.size() >= 2;

        const bool cascade3 =
            has_feature(out.cascade3_features, "<|im_start|>") &&
            has_feature(out.cascade3_features, "<|im_end|>") &&
            has_feature(out.cascade3_features, "<think>") &&
            has_feature(out.cascade3_features, "</think>") &&
            has_feature(out.cascade3_features, "<tools>") &&
            has_feature(out.cascade3_features, "enable_thinking") && !qwen4;

        if (qwen4 && glimmer)
        {
            out.ambiguous = true;
        }
        else if (qwen4)
        {
            out.codec = ChatTemplateCodec::Qwen4;
        }
        else if (glimmer)
        {
            out.codec = ChatTemplateCodec::Glimmer;
        }
        else if (cascade3)
        {
            out.codec = ChatTemplateCodec::Cascade3;
        }
        return out;
    }

    std::optional<ChatTemplateSource> read_chat_template_source(const std::string &model_path)
    {
        std::filesystem::path input(model_path);
        std::error_code ec;
        const bool is_dir = !model_path.empty() && std::filesystem::is_directory(input, ec);

        if (!model_path.empty() && !is_dir && std::filesystem::is_regular_file(input, ec))
        {
            try
            {
                const gguf::ModelIndex index = gguf::load_gguf_index(model_path);
                if (const auto tmpl = index.text("tokenizer.chat_template");
                    tmpl && !tmpl->empty())
                {
                    ChatTemplateSource source;
                    source.text = std::string(*tmpl);
                    source.location = "gguf:" + model_path + ":tokenizer.chat_template";
                    return source;
                }
            }
            catch (const std::exception &)
            {
                // Not a GGUF file (or a malformed one); sibling template files
                // are still a valid source. Any real model error surfaces when
                // the model is loaded.
            }
        }

        const std::filesystem::path dir =
            is_dir ? input
                   : (input.has_parent_path() ? input.parent_path() : std::filesystem::path("."));

        const auto jinja_path = dir / "chat_template.jinja";
        if (auto text = read_text_file(jinja_path); text && !text->empty())
        {
            ChatTemplateSource source;
            source.text = std::move(*text);
            source.location = jinja_path.string();
            return source;
        }

        const auto config_path = dir / "tokenizer_config.json";
        if (auto text = read_text_file(config_path); text && !text->empty())
        {
            nlohmann::json config;
            try
            {
                config = nlohmann::json::parse(*text);
            }
            catch (const std::exception &e)
            {
                throw std::invalid_argument("failed to parse tokenizer_config.json '" +
                                            config_path.string() + "': " + e.what());
            }
            if (config.is_object() && config.contains("chat_template") &&
                config.at("chat_template").is_string())
            {
                std::string tmpl = config.at("chat_template").get<std::string>();
                if (!tmpl.empty())
                {
                    ChatTemplateSource source;
                    source.text = std::move(tmpl);
                    source.location = config_path.string() + ":chat_template";
                    return source;
                }
            }
        }
        return std::nullopt;
    }

    ResolvedChatTemplate resolve_chat_template(const std::string &model_path,
                                               std::string_view explicit_codec,
                                               std::string_view model_name)
    {
        const std::string label = model_label(model_name, model_path);
        if (!valid_chat_template_codec_setting(explicit_codec))
        {
            throw std::invalid_argument(
                "model '" + label +
                "': chat_template_codec must be one of 'auto', 'qwen4', 'glimmer' or 'cascade3'");
        }
        if (const auto forced = parse_chat_template_codec(explicit_codec))
        {
            ResolvedChatTemplate resolved;
            resolved.codec = *forced;
            resolved.explicit_override = true;
            resolved.location = std::string("explicit:") + chat_template_codec_name(*forced);
            return resolved;
        }

        const auto source = read_chat_template_source(model_path);
        if (!source || source->text.empty())
        {
            throw std::invalid_argument(
                "model '" + label + "': no chat template found for '" + model_path +
                "'; set chat_template_codec to 'qwen4', 'glimmer' or 'cascade3' explicitly");
        }
        const ChatTemplateDetection detection = detect_chat_template(source->text);
        if (detection.ambiguous)
        {
            throw std::invalid_argument(
                "model '" + label + "': ambiguous chat template in " + source->location +
                " (matched multiple codecs); set chat_template_codec explicitly");
        }
        if (!detection.codec)
        {
            throw std::invalid_argument(
                "model '" + label + "': unsupported chat template in " + source->location +
                " (no supported codec matched); set chat_template_codec explicitly; "
                "Jinja templates are not interpreted at runtime");
        }

        ResolvedChatTemplate resolved;
        resolved.codec = *detection.codec;
        resolved.explicit_override = false;
        resolved.location = source->location;
        resolved.matched_features = *detection.codec == ChatTemplateCodec::Qwen4
                                        ? detection.qwen4_features
                                        : (*detection.codec == ChatTemplateCodec::Cascade3
                                               ? detection.cascade3_features
                                               : detection.glimmer_features);
        return resolved;
    }

} // namespace lajilao::server
