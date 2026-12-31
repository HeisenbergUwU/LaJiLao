#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>

namespace lajilao::server
{

    // OpenAI function tool definition (request `tools[]` entry).
    struct ToolDefinition
    {
        std::string name;
        std::string description;
        nlohmann::json parameters = nlohmann::json::object();
    };

    // OpenAI tool call: `arguments` is a JSON object serialized as a string.
    struct ToolCall
    {
        std::string id;
        std::string name;
        std::string arguments;
    };

    // One chat message, including optional reasoning / tool-call history fields
    // used by OpenAI-compatible clients such as pi.
    struct ChatMessage
    {
        std::string role = {};
        std::string content = {};
        std::string reasoning_content = {};
        std::vector<ToolCall> tool_calls = {};
        std::string tool_call_id = {};
        std::string name = {};
    };

    // Parsed chat generation output split into the Muse channels that map to
    // OpenAI reasoning_content, content and tool_calls.
    struct ChatOutput
    {
        std::string reasoning;
        std::string content;
        std::vector<ToolCall> tool_calls;
    };

    struct GenerationParams
    {
        int max_tokens = 128;
        float temperature = 0.0f;
        float top_p = 1.0f;
        int top_k = 0; // 0 disables top-k truncation
        // Track whether the request explicitly set each sampling field so the
        // model's official defaults can fill in only the omitted ones.
        bool temperature_set = false;
        bool top_p_set = false;
        bool top_k_set = false;
        std::vector<std::string> stop;
        bool stream = false;
        bool include_reasoning = true;
        std::vector<ToolDefinition> tools = {};
    };

    // Fills sampling fields the request omitted with the model's official
    // recommended defaults. Explicit request values (including temperature 0
    // for greedy) are preserved.
    void apply_sampling_defaults(GenerationParams &params, float temperature, float top_p,
                                 int top_k);

    // Escapes "<|" so message content cannot inject special/control tokens.
    std::string escape_special_text(const std::string &text);

    // Renders OpenAI-style chat messages with the Muse-Glimmer control tokens,
    // including reasoning_content, assistant tool_calls (<atem:function_calls>)
    // and role="tool" results (<tool_output>).
    std::string render_chat_prompt(const std::vector<ChatMessage> &messages);

    // Builds the single Muse-Glimmer system message from the server defaults,
    // caller instructions, OpenAI tool definitions and reasoning strength.
    std::string muse_system_prompt(
        int strength, const std::vector<ToolDefinition> &tools = {},
        const std::string &instructions = "");
    int parse_reasoning_effort(const nlohmann::json &body);

    // Parses OpenAI `tools[]`; returns empty when tools are absent or disabled
    // with tool_choice="none". Only function tools are supported.
    std::vector<ToolDefinition> parse_tools(const nlohmann::json &body);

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
                         std::mt19937_64 &rng, int top_k = 0);

    GenerationParams parse_generation_params(const nlohmann::json &body);

    // Parses OpenAI `messages[]`, accepting string/array/null content, assistant
    // reasoning_content/tool_calls and tool-role history.
    std::vector<ChatMessage> parse_chat_messages(const nlohmann::json &body);

    // Parses Muse-Glimmer channel output into reasoning, visible content and
    // OpenAI-style tool calls (from <atem:function_calls> blocks).
    ChatOutput parse_chat_output(const std::string &raw,
                                 const std::vector<ToolDefinition> &tools = {});

    // Renders OpenAI-style chat messages with the Qwen4 <|im_start|>/<think>/
    // <tool_call> protocol and effort/system/tool header.
    std::string render_qwen4_chat_prompt(
        const std::vector<ChatMessage> &messages, int strength,
        const std::vector<ToolDefinition> &tools = {});

    // Parses Qwen4 output (<think>...</think> + content + <tool_call> blocks)
    // into reasoning, visible content and OpenAI-style tool calls.
    ChatOutput parse_qwen4_chat_output(
        const std::string &raw, const std::vector<ToolDefinition> &tools = {},
        bool thinking_on = true);

    // Renders Cascade-3 ChatML chat messages (<|im_start|>/<think> + tool XML).
    std::string render_cascade3_chat_prompt(
        const std::vector<ChatMessage> &messages, int strength,
        const std::vector<ToolDefinition> &tools = {});

} // namespace lajilao::server
