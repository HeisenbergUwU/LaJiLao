#include "lajilao/server/chat_template.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace ct = lajilao::server;

namespace
{
    int g_failures = 0;
    int g_checks = 0;

#define CHECK(cond)                                                                 \
    do                                                                              \
    {                                                                               \
        ++g_checks;                                                                 \
        if (!(cond))                                                                \
        {                                                                           \
            ++g_failures;                                                           \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        }                                                                           \
    } while (0)

#define CHECK_THROW_MSG(expr, needle)                                           \
    do                                                                          \
    {                                                                           \
        ++g_checks;                                                             \
        bool thrown = false;                                                    \
        try                                                                     \
        {                                                                       \
            (void)(expr);                                                       \
        }                                                                       \
        catch (const std::invalid_argument &e)                                  \
        {                                                                       \
            thrown = true;                                                      \
            if (std::string(e.what()).find(needle) == std::string::npos)        \
            {                                                                   \
                ++g_failures;                                                   \
                std::cerr << "FAIL " << __FILE__ << ":" << __LINE__             \
                          << ": message '" << e.what() << "' lacks '" << needle \
                          << "'\n";                                             \
            }                                                                   \
        }                                                                       \
        catch (const std::exception &e)                                         \
        {                                                                       \
            ++g_failures;                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                 \
                      << ": wrong exception type: " << e.what() << "\n";       \
        }                                                                       \
        if (!thrown)                                                            \
        {                                                                       \
            ++g_failures;                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                 \
                      << ": no exception for " #expr "\n";                      \
        }                                                                       \
    } while (0)

    const std::string kQwen4Template = R"jinja({%- macro render_content(content) -%}
{%- if content is string -%}{{- content -}}{%- else -%}{{- content | tojson -}}{%- endif -%}
{%- endmacro -%}
{%- set ns = namespace(parts=[]) -%}
{%- set reasoning_effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + reasoning_effort + '.' -}}
{%- if tools -%}{{- render_tools(tools) | tojson -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
{%- if message.role == 'assistant' -%}
<|im_start|>assistant
{%- generation -%}<think>{{ message.reasoning_content | trim }}</think>{{ render_content(message.content) }}{%- endgeneration -%}
<|tool_call>
<function=bash>
<parameter=command>
ls
</parameter>
</function>
</tool_call>
<|im_end|>
{%- else -%}
<|im_start|>{{ message.role }}
{{ render_content(message.content) }}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>{%- endif -%})jinja";

    const std::string kGlimmerTemplate = R"jinja({%- set tools = tools | default(none) -%}
{%- macro esc(value) -%}{{- value | string | replace('<|', '< |') -}}{%- endmacro -%}
{%- macro render_atem(tc) -%}
<atem:function_calls>
<atem:invoke name="{{ tc.function.name }}">
<atem:parameter name="x">{{ tc.function.arguments | tojson }}</atem:parameter>
</atem:invoke>
</atem:function_calls>
{%- endmacro -%}
{{- bos_token -}}
<|start|>system<|message|>Reasoning strength: {{ reasoning_effort }}.<|eot|>
{%- for message in messages -%}
{%- if message.role == 'assistant' -%}
<|start|>assistant to=self<|message|>{{ message.reasoning_content }}<|eom|>
<|start|>assistant to=commentary<|message|>{{ message.content }}<|eom|>
<|start|>assistant to=user<|message|>{{ message.content }}<|eot|>
{%- endif -%}
{%- endfor -%}
<|start|>assistant)jinja";

    class TempDir
    {
    public:
        TempDir()
        {
            static int counter = 0;
            std::filesystem::create_directories("/tmp/opencode");
            path_ = "/tmp/opencode/lajilao_chat_template_test_" +
                    std::to_string(static_cast<long>(::getpid())) + "_" +
                    std::to_string(counter++);
            std::filesystem::create_directories(path_);
        }
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
        const std::filesystem::path &path() const { return path_; }

    private:
        std::filesystem::path path_;
    };

    void write_file(const std::filesystem::path &path, const std::string &text)
    {
        std::ofstream out(path, std::ios::binary);
        out << text;
    }

    class GgufBuilder
    {
    public:
        void raw(const void *p, size_t n)
        {
            const auto *b = static_cast<const uint8_t *>(p);
            bytes_.insert(bytes_.end(), b, b + n);
        }
        void u32(uint32_t v) { raw(&v, sizeof(v)); }
        void u64(uint64_t v) { raw(&v, sizeof(v)); }
        void str(const std::string &s)
        {
            u64(s.size());
            raw(s.data(), s.size());
        }
        void pad_to_alignment()
        {
            while (bytes_.size() % 32 != 0)
                bytes_.push_back(0);
        }
        const std::vector<uint8_t> &bytes() const { return bytes_; }

    private:
        std::vector<uint8_t> bytes_;
    };

    std::string make_gguf_with_template(const std::string &chat_template)
    {
        GgufBuilder b;
        b.raw("GGUF", 4);
        b.u32(3); // version
        b.u64(0); // tensor count
        b.u64(1); // metadata count
        b.str("tokenizer.chat_template");
        b.u32(8); // GGUF text kind
        b.str(chat_template);
        b.pad_to_alignment();
        return std::string(reinterpret_cast<const char *>(b.bytes().data()), b.bytes().size());
    }

    void test_detect_qwen4()
    {
        const ct::ChatTemplateDetection d = ct::detect_chat_template(kQwen4Template);
        CHECK(d.codec.has_value());
        if (d.codec)
            CHECK(*d.codec == ct::ChatTemplateCodec::Qwen4);
        CHECK(!d.ambiguous);
        CHECK(!d.qwen4_features.empty());
        CHECK(d.glimmer_features.empty());
    }

    void test_detect_glimmer()
    {
        const ct::ChatTemplateDetection d = ct::detect_chat_template(kGlimmerTemplate);
        CHECK(d.codec.has_value());
        if (d.codec)
            CHECK(*d.codec == ct::ChatTemplateCodec::Glimmer);
        CHECK(!d.ambiguous);
        CHECK(!d.glimmer_features.empty());
        CHECK(d.qwen4_features.empty());
    }

    void test_detect_unsupported_and_ambiguous()
    {
        const ct::ChatTemplateDetection plain =
            ct::detect_chat_template("{% for m in messages %}{{ m.content }}{% endfor %}");
        CHECK(!plain.codec.has_value());
        CHECK(!plain.ambiguous);
        CHECK(plain.qwen4_features.empty());
        CHECK(plain.glimmer_features.empty());

        // A generic ChatML template with no reasoning-effort protocol is not Qwen4.
        const ct::ChatTemplateDetection chatml = ct::detect_chat_template(
            "<|im_start|>user\n{{ m.content }}<|im_end|>\n<|im_start|>assistant\n");
        CHECK(!chatml.codec.has_value());
        CHECK(!chatml.ambiguous);

        const ct::ChatTemplateDetection both =
            ct::detect_chat_template(kQwen4Template + "\n" + kGlimmerTemplate);
        CHECK(!both.codec.has_value());
        CHECK(both.ambiguous);
        CHECK(!both.qwen4_features.empty());
        CHECK(!both.glimmer_features.empty());
    }

    void test_codec_setting_parsing()
    {
        CHECK(ct::valid_chat_template_codec_setting("auto"));
        CHECK(ct::valid_chat_template_codec_setting("qwen4"));
        CHECK(ct::valid_chat_template_codec_setting("glimmer"));
        CHECK(!ct::valid_chat_template_codec_setting(""));
        CHECK(!ct::valid_chat_template_codec_setting("Qwen4"));
        CHECK(!ct::valid_chat_template_codec_setting("other"));
        CHECK(!ct::parse_chat_template_codec("auto").has_value());
        CHECK(ct::parse_chat_template_codec("qwen4") == ct::ChatTemplateCodec::Qwen4);
        CHECK(ct::parse_chat_template_codec("glimmer") == ct::ChatTemplateCodec::Glimmer);
        CHECK(!ct::parse_chat_template_codec("other").has_value());
        CHECK(std::string(ct::chat_template_codec_name(ct::ChatTemplateCodec::Qwen4)) == "qwen4");
        CHECK(std::string(ct::chat_template_codec_name(ct::ChatTemplateCodec::Glimmer)) ==
              "glimmer");
        CHECK(ct::chat_template_codec_for_backend("qwen4") == ct::ChatTemplateCodec::Qwen4);
        CHECK(ct::chat_template_codec_for_backend("glimmer") == ct::ChatTemplateCodec::Glimmer);
        ct::require_chat_template_for_backend(ct::ChatTemplateCodec::Qwen4, "qwen4", "m");
        ct::require_chat_template_for_backend(ct::ChatTemplateCodec::Glimmer, "glimmer", "m");
        CHECK_THROW_MSG(
            ct::require_chat_template_for_backend(ct::ChatTemplateCodec::Glimmer, "qwen4", "m"),
            "does not match backend");
    }

    void test_read_sibling_sources()
    {
        TempDir dir;
        const auto model_path = dir.path() / "model.gguf";
        write_file(model_path, "not a real gguf");

        CHECK(!ct::read_chat_template_source(model_path.string()).has_value());

        write_file(dir.path() / "tokenizer_config.json",
                   R"({"chat_template": "{{ messages[0].content }}"})");
        auto from_config = ct::read_chat_template_source(model_path.string());
        CHECK(from_config.has_value());
        if (from_config)
        {
            CHECK(from_config->text == "{{ messages[0].content }}");
            CHECK(from_config->location.find("tokenizer_config.json") != std::string::npos);
        }

        // chat_template.jinja takes precedence over tokenizer_config.json.
        write_file(dir.path() / "chat_template.jinja", kQwen4Template);
        auto from_jinja = ct::read_chat_template_source(model_path.string());
        CHECK(from_jinja.has_value());
        if (from_jinja)
        {
            CHECK(from_jinja->text == kQwen4Template);
            CHECK(from_jinja->location.find("chat_template.jinja") != std::string::npos);
        }
    }

    void test_read_gguf_metadata()
    {
        TempDir dir;
        const auto model_path = dir.path() / "model.gguf";
        write_file(model_path, make_gguf_with_template(kGlimmerTemplate));

        auto source = ct::read_chat_template_source(model_path.string());
        CHECK(source.has_value());
        if (source)
        {
            CHECK(source->text == kGlimmerTemplate);
            CHECK(source->location.find("tokenizer.chat_template") != std::string::npos);
        }
    }

    void test_resolve_auto_and_override()
    {
        TempDir dir;
        const auto model_path = dir.path() / "model.gguf";
        write_file(model_path, "not a real gguf");
        write_file(dir.path() / "chat_template.jinja", kQwen4Template);

        const auto resolved =
            ct::resolve_chat_template(model_path.string(), "auto", "qwen-model");
        CHECK(resolved.codec == ct::ChatTemplateCodec::Qwen4);
        CHECK(!resolved.explicit_override);
        CHECK(!resolved.matched_features.empty());
        CHECK(resolved.location.find("chat_template.jinja") != std::string::npos);

        TempDir unknown_dir;
        const auto unknown_model = unknown_dir.path() / "model.gguf";
        write_file(unknown_model, "not a real gguf");
        write_file(unknown_dir.path() / "chat_template.jinja",
                   "{% for m in messages %}{{ m.content }}{% endfor %}");
        CHECK_THROW_MSG(
            ct::resolve_chat_template(unknown_model.string(), "auto", "mystery"),
            "unsupported chat template");
        CHECK_THROW_MSG(
            ct::resolve_chat_template(unknown_model.string(), "auto", "mystery"),
            "chat_template_codec");
        CHECK_THROW_MSG(
            ct::resolve_chat_template(unknown_model.string(), "auto", "mystery"), "mystery");

        const auto forced =
            ct::resolve_chat_template(unknown_model.string(), "qwen4", "mystery");
        CHECK(forced.codec == ct::ChatTemplateCodec::Qwen4);
        CHECK(forced.explicit_override);
        CHECK(forced.location.find("explicit") != std::string::npos);

        TempDir ambiguous_dir;
        const auto ambiguous_model = ambiguous_dir.path() / "model.gguf";
        write_file(ambiguous_model, "not a real gguf");
        write_file(ambiguous_dir.path() / "chat_template.jinja",
                   kQwen4Template + "\n" + kGlimmerTemplate);
        CHECK_THROW_MSG(
            ct::resolve_chat_template(ambiguous_model.string(), "auto"),
            "ambiguous");
        CHECK_THROW_MSG(
            ct::resolve_chat_template(ambiguous_model.string(), "auto"),
            "chat_template_codec");

        TempDir empty_dir;
        const auto empty_model = empty_dir.path() / "model.gguf";
        write_file(empty_model, "not a real gguf");
        CHECK_THROW_MSG(ct::resolve_chat_template(empty_model.string(), "auto"),
                        "no chat template");
        CHECK_THROW_MSG(ct::resolve_chat_template(empty_model.string(), "auto"),
                        "chat_template_codec");
        const auto forced_missing =
            ct::resolve_chat_template(empty_model.string(), "glimmer");
        CHECK(forced_missing.codec == ct::ChatTemplateCodec::Glimmer);
        CHECK(forced_missing.explicit_override);
        CHECK_THROW_MSG(ct::resolve_chat_template(empty_model.string(), "bogus"),
                        "chat_template_codec must be");
    }

} // namespace

int main()
{
    test_detect_qwen4();
    test_detect_glimmer();
    test_detect_unsupported_and_ambiguous();
    test_codec_setting_parsing();
    test_read_sibling_sources();
    test_read_gguf_metadata();
    test_resolve_auto_and_override();
    std::cout << (g_failures == 0 ? "OK" : "FAILED") << " (" << g_checks << " checks, "
              << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
