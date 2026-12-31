#include "lajilao/server/openai.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sstream>

namespace lajilao::server
{
    namespace
    {
        const char *kAssistantMarker = "to=user<|message|>";
        const char *kAtemOpen = "<atem:function_calls>";
        const char *kAtemClose = "</atem:function_calls>";

        std::string replace_all(std::string s, const std::string &from, const std::string &to)
        {
            if (from.empty())
                return s;
            size_t pos = 0;
            while ((pos = s.find(from, pos)) != std::string::npos)
            {
                s.replace(pos, from.size(), to);
                pos += to.size();
            }
            return s;
        }

        std::string escape_attr(const std::string &value)
        {
            std::string out = escape_special_text(value);
            for (char &c : out)
                if (c == '\r' || c == '\n')
                    c = ' ';
            std::string esc;
            esc.reserve(out.size() + 16);
            for (char c : out)
            {
                switch (c)
                {
                case '&': esc += "&amp;"; break;
                case '"': esc += "&quot;"; break;
                case '\'': esc += "&#39;"; break;
                case '<': esc += "&lt;"; break;
                case '>': esc += "&gt;"; break;
                default: esc.push_back(c); break;
                }
            }
            return esc;
        }

        std::string unescape_attr(std::string s)
        {
            s = replace_all(std::move(s), "&quot;", "\"");
            s = replace_all(std::move(s), "&#39;", "'");
            s = replace_all(std::move(s), "&lt;", "<");
            s = replace_all(std::move(s), "&gt;", ">");
            s = replace_all(std::move(s), "&amp;", "&");
            return s;
        }

        std::string json_quoted(const std::string &value)
        {
            return escape_special_text(nlohmann::json(value).dump());
        }

        std::string render_atem_value(const nlohmann::json &v)
        {
            if (v.is_string())
                return escape_special_text(v.get<std::string>());
            if (v.is_boolean())
                return v.get<bool>() ? "true" : "false";
            if (v.is_null())
                return "null";
            return escape_special_text(v.dump());
        }

        // Renders an OpenAI tool call back into Muse-Glimmer's native atem block.
        std::string render_atem(const ToolCall &tc)
        {
            nlohmann::json args;
            try
            {
                args = nlohmann::json::parse(tc.arguments);
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("tool_call arguments must be valid JSON");
            }
            if (!args.is_object())
                throw std::invalid_argument("tool_call arguments must be a JSON object");
            std::string out = "<atem:function_calls>\n<atem:invoke name=\"" +
                              escape_attr(tc.name) + "\">\n";
            for (auto it = args.begin(); it != args.end(); ++it)
            {
                out += "<atem:parameter name=\"" + escape_attr(it.key()) + "\">" +
                       render_atem_value(it.value()) + "</atem:parameter>\n";
            }
            out += "</atem:invoke>\n</atem:function_calls>";
            return out;
        }

        // Mirrors the Muse-Glimmer chat template's tool-definition section:
        // invocation syntax, JSONSchema list and parallel-call constraints.
        std::string render_tool_definitions(const std::vector<ToolDefinition> &tools)
        {
            std::string out =
                "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
                "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
                "<atem:function_calls>\n"
                "<atem:invoke name=\"$FUNCTION_NAME\">\n"
                "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
                "...\n"
                "</atem:invoke>\n"
                "</atem:function_calls>\n\n"
                "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
                "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
                "parsed with regular expressions.\n"
                "Here are the functions available in JSONSchema format:\n"
                "// Tool metadata\n"
                "{\"name\": \"\", \"description\": \"\"}\n"
                "// Function schemas";
            for (const auto &tool : tools)
            {
                nlohmann::json params = tool.parameters.is_object()
                                            ? tool.parameters
                                            : nlohmann::json::object();
                if (params.empty())
                {
                    params = {{"type", "object"},
                              {"properties", nlohmann::json::object()},
                              {"additionalProperties", false}};
                }
                else if (!params.contains("additionalProperties"))
                {
                    params["additionalProperties"] = false;
                }
                out += "\n{\"name\": " + json_quoted(tool.name) +
                       ", \"description\": " + json_quoted(tool.description) +
                       ", \"parameters\": " + escape_special_text(params.dump()) + "}";
            }
            out += "\n\n"
                   "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
                   "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
                   "to=example_tool_name_1.example_function_name_1\n\n"
                   "<atem:function_calls>\n"
                   "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
                   "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
                   "</atem:invoke>\n"
                   "</atem:function_calls>\n\n"
                   "to=example_tool_name_2.example_function_name_2\n\n"
                   "<atem:function_calls>\n"
                   "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
                   "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
                   "that can span\n"
                   "\"multiple\" lines\n"
                   "</atem:parameter>\n"
                   "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
                   "</atem:invoke>\n"
                   "</atem:function_calls>\n\n"
                   "Tool Use Constraints:\n"
                   "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
            return out;
        }

        std::string resolve_tool_name(const std::vector<ChatMessage> &messages,
                                      const ChatMessage &msg)
        {
            if (!msg.name.empty())
                return msg.name;
            if (!msg.tool_call_id.empty())
            {
                for (const auto &m : messages)
                {
                    for (const auto &tc : m.tool_calls)
                    {
                        if (tc.id == msg.tool_call_id && !tc.name.empty())
                            return tc.name;
                    }
                }
            }
            return {};
        }
    }

    std::string escape_special_text(const std::string &text)
    {
        std::string out;
        out.reserve(text.size());
        for (size_t i = 0; i < text.size(); ++i)
        {
            if (text[i] == '<' && i + 1 < text.size() && text[i + 1] == '|')
            {
                out += "< |";
                ++i;
            }
            else
            {
                out.push_back(text[i]);
            }
        }
        return out;
    }

    std::string render_chat_prompt(const std::vector<ChatMessage> &messages)
    {
        if (messages.empty())
            throw std::invalid_argument("messages must not be empty");
        std::string out;
        for (size_t idx = 0; idx < messages.size(); ++idx)
        {
            const auto &m = messages[idx];
            if (m.role.empty())
                throw std::invalid_argument("message role must not be empty");
            const bool next_same_role =
                idx + 1 < messages.size() && messages[idx + 1].role == m.role;
            const std::string end_token = next_same_role ? "<|eom|>" : "<|eot|>";
            if (m.role == "system" || m.role == "developer" || m.role == "user")
            {
                out += "<|start|>" + m.role + "<|message|>";
                out += escape_special_text(m.content);
                out += "<|eot|>";
            }
            else if (m.role == "assistant")
            {
                if (!m.reasoning_content.empty())
                {
                    out += "<|start|>assistant to=self<|message|>";
                    out += escape_special_text(m.reasoning_content);
                    out += "<|eom|>";
                }
                const std::string body = escape_special_text(m.content);
                if (!m.tool_calls.empty())
                {
                    if (!body.empty())
                    {
                        out += "<|start|>assistant to=commentary<|message|>";
                        out += body;
                        out += "<|eom|>";
                    }
                    for (size_t i = 0; i < m.tool_calls.size(); ++i)
                    {
                        const auto &tc = m.tool_calls[i];
                        out += "<|start|>assistant to=" + escape_attr(tc.name) +
                               "<|message|>";
                        out += render_atem(tc);
                        out += (i + 1 == m.tool_calls.size()) ? end_token : "<|eom|>";
                    }
                }
                else if (!body.empty() || m.reasoning_content.empty())
                {
                    out += "<|start|>assistant to=user<|message|>";
                    out += body;
                    out += "<|eot|>";
                }
            }
            else if (m.role == "tool")
            {
                const std::string name = resolve_tool_name(messages, m);
                if (name.empty())
                    throw std::invalid_argument(
                        "tool message has no name and no matching tool_call_id");
                out += "<|start|>tool " + escape_attr(name) +
                       "<|message|><tool_output name=\"" + escape_attr(name) + "\">\n";
                out += escape_special_text(m.content);
                out += "\n</tool_output><|eot|>";
            }
            else
            {
                out += "<|start|>" + m.role + "<|message|>";
                out += escape_special_text(m.content);
                out += "<|eot|>";
            }
        }
        out += "<|start|>assistant";
        return out;
    }

    std::string muse_system_prompt(int strength, const std::vector<ToolDefinition> &tools,
                                   const std::string &instructions)
    {
        std::time_t now = std::time(nullptr);
        char date_buf[32] = "2026-01-01";
        if (const std::tm *tm = std::localtime(&now))
            std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%d", tm);
        std::string instr = instructions;
        instr = replace_all(std::move(instr), "Reasoning effort", "Reasoning strength");
        instr = replace_all(std::move(instr), "Reasoning Effort", "Reasoning Strength");
        instr = replace_all(std::move(instr), "reasoning effort", "reasoning strength");
        instr = replace_all(std::move(instr), "REASONING EFFORT", "REASONING STRENGTH");
        std::string out =
            "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
            "Knowledge cutoff: 2026-02-28.\n\n"
            "Current date: ";
        out += date_buf;
        out += ".\n\n";
        if (!instr.empty())
        {
            out += instr;
            out += "\n\n";
        }
        if (!tools.empty())
        {
            out += render_tool_definitions(tools);
            out += "\n\n";
        }
        out += "Reasoning strength: " + std::to_string(strength) + ".\n\n";
        if (strength <= 0)
            out += "Answer directly in the \"user\" channel. Do not use the \"self\" reasoning "
                   "channel.\n\n";
        out += "Use the appropriate recipient for each message:\n\n"
               "- \"self\": private reasoning and tool planning.\n"
               "- \"commentary\": user-visible intermediate updates while the assistant will continue "
               "working, including messages sent to the user before or between tool calls.\n";
        if (!tools.empty())
            out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        out += "- \"user\": messages that end the assistant turn, such as a completed response or "
               "clarification question that waits for the user's reply; do not use for pre-tool "
               "updates or partial responses.\n\n"
               "# Valid recipients: \"self\", \"commentary\"";
        if (!tools.empty())
            out += ", \"[func_name] (e.g., " + escape_attr(tools.front().name) + ")\"";
        out += ", \"user\".";
        return out;
    }

    int parse_reasoning_effort(const nlohmann::json &body)
    {
        if (!body.is_object() || !body.contains("reasoning_effort") ||
            body.at("reasoning_effort").is_null())
            return 8;
        if (!body.at("reasoning_effort").is_string())
            throw std::invalid_argument("reasoning_effort must be a string");
        std::string effort = body.at("reasoning_effort").get<std::string>();
        std::transform(effort.begin(), effort.end(), effort.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (effort == "off" || effort == "none" || effort == "disabled" || effort == "false")
            return 0;
        if (effort == "low" || effort == "minimal")
            return 8;
        if (effort == "medium")
            return 32;
        if (effort == "high")
            return 256;
        if (effort == "xhigh" || effort == "max" || effort == "maximum")
            return 512;
        throw std::invalid_argument(
            "reasoning_effort must be one of off, low, medium, high, xhigh");
    }

    size_t earliest_stop(const std::string &text, const std::vector<std::string> &stop)
    {
        size_t best = std::string::npos;
        for (const auto &s : stop)
        {
            if (s.empty())
                continue;
            const size_t pos = text.find(s);
            if (pos != std::string::npos && (best == std::string::npos || pos < best))
                best = pos;
        }
        return best;
    }

    std::string apply_stop_sequence(const std::string &text,
                                    const std::vector<std::string> &stop, bool *stopped)
    {
        const size_t best = earliest_stop(text, stop);
        if (stopped)
            *stopped = (best != std::string::npos);
        return best == std::string::npos ? text : text.substr(0, best);
    }

    size_t stream_emit_limit(const std::string &text, const std::vector<std::string> &stop,
                             bool *stopped)
    {
        const size_t best = earliest_stop(text, stop);
        if (best != std::string::npos)
        {
            if (stopped)
                *stopped = true;
            return best;
        }
        if (stopped)
            *stopped = false;

        // Hold back a trailing suffix that could be the start of a stop string.
        size_t holdback = 0;
        for (const auto &s : stop)
        {
            if (s.empty())
                continue;
            const size_t max_l = std::min(s.size() - 1, text.size());
            for (size_t l = max_l; l > holdback; --l)
            {
                if (std::memcmp(text.data() + text.size() - l, s.data(), l) == 0)
                {
                    holdback = l;
                    break;
                }
            }
        }
        // Hold back an incomplete trailing UTF-8 codepoint.
        size_t utf8_tail = 0;
        if (!text.empty())
        {
            const size_t max_check = std::min<size_t>(4, text.size());
            for (size_t l = 1; l <= max_check; ++l)
            {
                const unsigned char c =
                    static_cast<unsigned char>(text[text.size() - l]);
                if ((c & 0xC0u) != 0x80u)
                {
                    size_t need = 1;
                    if ((c & 0xE0u) == 0xC0u)
                        need = 2;
                    else if ((c & 0xF0u) == 0xE0u)
                        need = 3;
                    else if ((c & 0xF8u) == 0xF0u)
                        need = 4;
                    if (need > l)
                        utf8_tail = l;
                    break;
                }
            }
            if (utf8_tail == 0)
            {
                bool all_cont = true;
                for (size_t l = 1; l <= max_check; ++l)
                {
                    if ((static_cast<unsigned char>(text[text.size() - l]) & 0xC0u) !=
                        0x80u)
                    {
                        all_cont = false;
                        break;
                    }
                }
                if (all_cont)
                    utf8_tail = max_check;
            }
        }
        const size_t hold = std::max(holdback, utf8_tail);
        if (hold >= text.size())
            return 0;
        return text.size() - hold;
    }

    std::string extract_chat_visible(const std::string &raw)
    {
        const size_t pos = raw.rfind(kAssistantMarker);
        if (pos == std::string::npos)
            return raw;
        return raw.substr(pos + std::string(kAssistantMarker).size());
    }

    int32_t sample_token(const std::vector<float> &logits, float temperature, float top_p,
                         std::mt19937_64 &rng, int top_k)
    {
        if (logits.empty())
            throw std::runtime_error("sample_token: empty logits");
        if (temperature <= 0.0f)
        {
            int32_t best = 0;
            float best_v = logits[0];
            for (size_t i = 1; i < logits.size(); ++i)
            {
                if (logits[i] > best_v)
                {
                    best_v = logits[i];
                    best = static_cast<int32_t>(i);
                }
            }
            return best;
        }
        if (top_p <= 0.0f || top_p > 1.0f)
            throw std::invalid_argument("top_p must be in (0, 1]");

        const float inv_t = 1.0f / temperature;
        float max_v = logits[0] * inv_t;
        for (size_t i = 1; i < logits.size(); ++i)
            max_v = std::max(max_v, logits[i] * inv_t);

        std::vector<std::pair<float, int32_t>> candidates;
        candidates.reserve(logits.size());
        double total = 0.0;
        for (size_t i = 0; i < logits.size(); ++i)
        {
            const float v = logits[i] * inv_t;
            const float p = std::exp(v - max_v);
            candidates.emplace_back(p, static_cast<int32_t>(i));
            total += p;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto &a, const auto &b)
                  {
                      if (a.first != b.first)
                          return a.first > b.first;
                      return a.second < b.second;
                  });

        const size_t limit_k =
            top_k > 0 ? std::min(candidates.size(), static_cast<size_t>(top_k))
                      : candidates.size();
        double cumulative = 0.0;
        size_t kept = 0;
        for (; kept < limit_k; ++kept)
        {
            cumulative += candidates[kept].first / total;
            if (cumulative >= top_p)
            {
                ++kept;
                break;
            }
        }
        if (kept == 0)
            kept = 1;
        double kept_total = 0.0;
        for (size_t i = 0; i < kept; ++i)
            kept_total += candidates[i].first;
        std::uniform_real_distribution<double> dist(0.0, kept_total);
        const double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < kept; ++i)
        {
            acc += candidates[i].first;
            if (r <= acc)
                return candidates[i].second;
        }
        return candidates[kept - 1].second;
    }

    GenerationParams parse_generation_params(const nlohmann::json &body)
    {
        if (!body.is_object())
            throw std::invalid_argument("request body must be a JSON object");
        GenerationParams p;
        const char *max_tokens_field =
            body.contains("max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
        if (body.contains(max_tokens_field))
        {
            const auto &v = body.at(max_tokens_field);
            if (!v.is_number_integer())
                throw std::invalid_argument(std::string(max_tokens_field) +
                                            " must be an integer");
            const long long n = v.get<long long>();
            if (n <= 0 || n > 1000000)
                throw std::invalid_argument(std::string(max_tokens_field) +
                                            " must be positive");
            p.max_tokens = static_cast<int>(n);
        }
        if (body.contains("temperature"))
        {
            const auto &v = body.at("temperature");
            if (!v.is_number())
                throw std::invalid_argument("temperature must be a number");
            p.temperature = v.get<float>();
            if (!std::isfinite(p.temperature) || p.temperature < 0.0f || p.temperature > 10.0f)
                throw std::invalid_argument("temperature must be in [0, 10]");
            p.temperature_set = true;
        }
        if (body.contains("top_p"))
        {
            const auto &v = body.at("top_p");
            if (!v.is_number())
                throw std::invalid_argument("top_p must be a number");
            p.top_p = v.get<float>();
            if (!std::isfinite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f)
                throw std::invalid_argument("top_p must be in (0, 1]");
            p.top_p_set = true;
        }
        if (body.contains("top_k"))
        {
            const auto &v = body.at("top_k");
            if (!v.is_number_integer())
                throw std::invalid_argument("top_k must be an integer");
            const long long k = v.get<long long>();
            if (k < 0 || k > 1024)
                throw std::invalid_argument("top_k must be in [0, 1024]");
            p.top_k = static_cast<int>(k);
            p.top_k_set = true;
        }
        if (body.contains("stream"))
        {
            const auto &v = body.at("stream");
            if (!v.is_boolean())
                throw std::invalid_argument("stream must be a boolean");
            p.stream = v.get<bool>();
        }
        if (body.contains("stop"))
        {
            const auto &v = body.at("stop");
            if (v.is_string())
            {
                p.stop.push_back(v.get<std::string>());
            }
            else if (v.is_array())
            {
                for (const auto &s : v)
                {
                    if (!s.is_string())
                        throw std::invalid_argument("stop array must contain strings");
                    p.stop.push_back(s.get<std::string>());
                }
            }
            else if (!v.is_null())
            {
                throw std::invalid_argument("stop must be a string or array of strings");
            }
        }
        return p;
    }

    void apply_sampling_defaults(GenerationParams &params, float temperature, float top_p,
                                 int top_k)
    {
        if (!params.temperature_set)
            params.temperature = temperature;
        if (!params.top_p_set)
            params.top_p = top_p;
        if (!params.top_k_set)
            params.top_k = top_k;
    }

    namespace
    {
        bool starts_at(const std::string &s, size_t pos, const char *lit)
        {
            const size_t n = std::strlen(lit);
            return pos <= s.size() && s.size() - pos >= n &&
                   s.compare(pos, n, lit) == 0;
        }

        bool is_prefix_at(const std::string &s, size_t pos, const char *lit)
        {
            const size_t n = std::strlen(lit);
            const size_t rem = s.size() - pos;
            return rem < n && s.compare(pos, rem, lit, rem) == 0;
        }

        // Length of the trailing suffix that is a proper prefix of `tag`
        // (used to hold back partial tags while streaming).
        size_t partial_tag_suffix_len(const std::string &text, const char *tag)
        {
            const size_t n = std::strlen(tag);
            const size_t max_len = std::min(text.size(), n - 1);
            for (size_t len = max_len; len >= 1; --len)
                if (text.compare(text.size() - len, len, tag, 0, len) == 0)
                    return len;
            return 0;
        }

        std::string trim_ws(const std::string &s)
        {
            size_t b = 0, e = s.size();
            while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n'))
                ++b;
            while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                             s[e - 1] == '\n'))
                --e;
            return s.substr(b, e - b);
        }

        std::string extract_quoted_attr(const std::string &header, const std::string &key)
        {
            size_t k = header.find(key);
            while (k != std::string::npos)
            {
                if (k == 0 ||
                    !(std::isalnum(static_cast<unsigned char>(header[k - 1])) ||
                      header[k - 1] == '_' || header[k - 1] == '-'))
                {
                    size_t eq = header.find('=', k + key.size());
                    if (eq != std::string::npos)
                    {
                        size_t q = eq + 1;
                        while (q < header.size() &&
                               std::isspace(static_cast<unsigned char>(header[q])))
                            ++q;
                        if (q < header.size() &&
                            (header[q] == '"' || header[q] == '\''))
                        {
                            const char quote = header[q];
                            const size_t end = header.find(quote, q + 1);
                            if (end != std::string::npos)
                                return header.substr(q + 1, end - q - 1);
                        }
                    }
                }
                k = header.find(key, k + key.size());
            }
            return {};
        }

        std::string tool_param_type(const std::vector<ToolDefinition> &tools,
                                    const std::string &tool_name, const std::string &param)
        {
            for (const auto &tool : tools)
            {
                if (tool.name != tool_name || !tool.parameters.is_object())
                    continue;
                if (!tool.parameters.contains("properties") ||
                    !tool.parameters.at("properties").is_object())
                    return {};
                const auto &props = tool.parameters.at("properties");
                if (!props.contains(param) || !props.at(param).is_object())
                    return {};
                const auto &prop = props.at(param);
                if (!prop.contains("type"))
                    return {};
                const auto &t = prop.at("type");
                if (t.is_string())
                    return t.get<std::string>();
                if (t.is_array() && !t.empty() && t[0].is_string())
                    return t[0].get<std::string>();
                return {};
            }
            return {};
        }

        nlohmann::json coerce_param_value(const std::string &raw, const std::string &type)
        {
            auto try_parse = [&]() -> nlohmann::json
            {
                try
                {
                    return nlohmann::json::parse(raw);
                }
                catch (const std::exception &)
                {
                    return nullptr;
                }
            };
            if (type == "string")
                return raw;
            if (type == "boolean")
            {
                if (raw == "true")
                    return true;
                if (raw == "false")
                    return false;
                const auto v = try_parse();
                return v.is_boolean() ? v : nlohmann::json(raw);
            }
            if (type == "integer" || type == "number")
            {
                const auto v = try_parse();
                return v.is_number() ? v : nlohmann::json(raw);
            }
            if (type == "object" || type == "array")
            {
                const auto v = try_parse();
                if ((type == "object" && v.is_object()) ||
                    (type == "array" && v.is_array()))
                    return v;
                return raw;
            }
            // No schema type: parse JSON structures and bare scalars, keep
            // everything else as a plain string.
            const std::string trimmed = trim_ws(raw);
            if (!trimmed.empty())
            {
                const char c = trimmed[0];
                const bool maybe_value =
                    c == '{' || c == '[' || c == '-' ||
                    std::isdigit(static_cast<unsigned char>(c)) ||
                    trimmed == "true" || trimmed == "false" || trimmed == "null";
                if (maybe_value)
                {
                    const auto v = try_parse();
                    if (!v.is_null() || trimmed == "null")
                        return v;
                }
            }
            return raw;
        }

        std::string make_tool_call_id(const std::string &name,
                                      const std::string &arguments, size_t index)
        {
            uint64_t h = 1469598103934665603ull;
            auto feed = [&](const std::string &part)
            {
                for (unsigned char c : part)
                {
                    h ^= c;
                    h *= 1099511628211ull;
                }
            };
            feed(name);
            feed("\n");
            feed(arguments);
            feed("\n");
            feed(std::to_string(index));
            std::ostringstream ss;
            ss << "call_" << std::hex << h;
            return ss.str();
        }

        // Parses complete <atem:invoke> blocks inside model output. Parameter
        // values are coerced using the request's tool schema when available;
        // incomplete blocks are ignored so streaming can call this per token.
        std::vector<ToolCall> parse_atem_invocations(
            const std::string &text, const std::vector<ToolDefinition> &tools, size_t &counter)
        {
            std::vector<ToolCall> calls;
            static const char *kInvokeOpen = "<atem:invoke";
            static const char *kInvokeClose = "</atem:invoke>";
            static const char *kParamOpen = "<atem:parameter";
            static const char *kParamClose = "</atem:parameter>";
            size_t pos = 0;
            while (true)
            {
                const size_t inv = text.find(kInvokeOpen, pos);
                if (inv == std::string::npos)
                    break;
                const size_t open_end = text.find('>', inv);
                if (open_end == std::string::npos)
                    break;
                const std::string header = text.substr(
                    inv + std::strlen(kInvokeOpen),
                    open_end - inv - std::strlen(kInvokeOpen));
                const std::string name = unescape_attr(extract_quoted_attr(header, "name"));
                if (name.empty())
                {
                    pos = open_end + 1;
                    continue;
                }
                const size_t close = text.find(kInvokeClose, open_end + 1);
                if (close == std::string::npos)
                    break;
                const std::string body =
                    text.substr(open_end + 1, close - open_end - 1);
                nlohmann::json args = nlohmann::json::object();
                size_t p = 0;
                bool incomplete = false;
                while (true)
                {
                    const size_t par = body.find(kParamOpen, p);
                    if (par == std::string::npos)
                        break;
                    const size_t par_gt = body.find('>', par);
                    if (par_gt == std::string::npos)
                    {
                        incomplete = true;
                        break;
                    }
                    const std::string pheader =
                        body.substr(par + std::strlen(kParamOpen),
                                    par_gt - par - std::strlen(kParamOpen));
                    const std::string pname =
                        unescape_attr(extract_quoted_attr(pheader, "name"));
                    if (pname.empty())
                    {
                        p = par_gt + 1;
                        continue;
                    }
                    const size_t pclose = body.find(kParamClose, par_gt + 1);
                    if (pclose == std::string::npos)
                    {
                        incomplete = true;
                        break;
                    }
                    const std::string value =
                        body.substr(par_gt + 1, pclose - par_gt - 1);
                    args[pname] = coerce_param_value(
                        value, tool_param_type(tools, name, pname));
                    p = pclose + std::strlen(kParamClose);
                }
                if (incomplete)
                    break;
                const std::string arguments = args.dump();
                ToolCall call;
                call.id = make_tool_call_id(name, arguments, counter);
                call.name = name;
                call.arguments = arguments;
                calls.push_back(std::move(call));
                ++counter;
                pos = close + std::strlen(kInvokeClose);
            }
            return calls;
        }

        // Some outputs wrap atem in a visible channel (e.g. to=user). Extract
        // complete blocks as tool calls and hold back partial tags while streaming.
        void extract_embedded_atem(std::string &content,
                                   const std::vector<ToolDefinition> &tools,
                                   std::vector<ToolCall> &tool_calls, size_t &counter)
        {
            const std::string open = kAtemOpen;
            const std::string close = kAtemClose;
            while (true)
            {
                const size_t start = content.find(open);
                if (start == std::string::npos)
                    break;
                const size_t end = content.find(close, start + open.size());
                if (end == std::string::npos)
                {
                    content.erase(start);
                    break;
                }
                const std::string block =
                    content.substr(start, end + close.size() - start);
                auto calls = parse_atem_invocations(block, tools, counter);
                tool_calls.insert(tool_calls.end(), calls.begin(), calls.end());
                content.erase(start, block.size());
            }
            // Hold back a trailing partial opening tag while streaming.
            const size_t hold = partial_tag_suffix_len(content, open.c_str());
            if (hold)
                content.erase(content.size() - hold);
        }
    }

    std::vector<ToolDefinition> parse_tools(const nlohmann::json &body)
    {
        if (!body.is_object() || !body.contains("tools") || body.at("tools").is_null())
            return {};
        if (body.contains("tool_choice") && body.at("tool_choice").is_string() &&
            body.at("tool_choice").get<std::string>() == "none")
            return {};
        const auto &raw_tools = body.at("tools");
        if (!raw_tools.is_array())
            throw std::invalid_argument("tools must be an array");
        std::vector<ToolDefinition> out;
        for (const auto &tool : raw_tools)
        {
            if (!tool.is_object())
                throw std::invalid_argument("each tool must be an object");
            if (tool.contains("type") && tool.at("type").is_string() &&
                tool.at("type").get<std::string>() != "function")
                continue;
            const nlohmann::json &fn =
                tool.contains("function") ? tool.at("function") : tool;
            if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string() ||
                fn.at("name").get<std::string>().empty())
                throw std::invalid_argument("each function tool needs a string name");
            ToolDefinition def;
            def.name = fn.at("name").get<std::string>();
            if (fn.contains("description") && fn.at("description").is_string())
                def.description = fn.at("description").get<std::string>();
            if (fn.contains("parameters") && !fn.at("parameters").is_null())
            {
                if (!fn.at("parameters").is_object())
                    throw std::invalid_argument("tool parameters must be an object");
                def.parameters = fn.at("parameters");
            }
            out.push_back(std::move(def));
        }
        return out;
    }

    // State machine over Muse channel headers (to=self/commentary/user/tool):
    // self -> reasoning, commentary/user -> content, function recipient ->
    // tool_calls. Plain text without headers is treated as content.
    ChatOutput parse_chat_output(const std::string &raw,
                                 const std::vector<ToolDefinition> &tools)
    {
        struct Segment
        {
            int mode = 0; // 1 = reasoning, 2 = visible/tool channel
            std::string recipient;
            std::string text;
        };
        std::vector<Segment> segments;
        int mode = 0;
        std::string recipient;
        std::string buf;
        auto flush = [&]()
        {
            if (!buf.empty() || mode == 1 || mode == 2)
            {
                if (!buf.empty())
                    segments.push_back(Segment{mode, recipient, std::move(buf)});
                buf.clear();
            }
        };
        size_t i = 0;
        while (i < raw.size())
        {
            if (mode == 0)
            {
                if (starts_at(raw, i, "<|start|>"))
                {
                    i += 9;
                    if (raw.compare(i, 9, "assistant") == 0)
                        i += 9;
                    continue;
                }
                if (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n')
                {
                    ++i;
                    continue;
                }
                if (starts_at(raw, i, "<|eom|>"))
                {
                    i += 7;
                    continue;
                }
                if (starts_at(raw, i, "<|eot|>"))
                {
                    i += 7;
                    continue;
                }
                if (starts_at(raw, i, "<|message|>"))
                {
                    i += 11;
                    continue;
                }
                if (raw.compare(i, 2, "to") == 0 || is_prefix_at(raw, i, "to="))
                {
                    if (is_prefix_at(raw, i, "to="))
                        break;
                    const size_t gt = raw.find("<|message|>", i + 3);
                    if (gt == std::string::npos)
                    {
                        if (raw.size() - i <= 256)
                            break;
                        mode = 2;
                        recipient.clear();
                        continue;
                    }
                    recipient = trim_ws(raw.substr(i + 3, gt - i - 3));
                    i = gt + 11;
                    mode = (recipient == "self") ? 1 : 2;
                    continue;
                }
                if (raw[i] == '<' && is_prefix_at(raw, i, "<|"))
                    break;
                if (raw[i] == '<' && starts_at(raw, i, "<|"))
                {
                    const size_t end = raw.find("|>", i + 2);
                    if (end == std::string::npos)
                        break;
                    i = end + 2;
                    continue;
                }
                if (raw[i] == '<')
                {
                    bool prefix = false;
                    for (const char *m : {"<|start|>", "<|message|>", "<|eom|>",
                                          "<|eot|>"})
                        if (is_prefix_at(raw, i, m))
                            prefix = true;
                    if (prefix)
                        break;
                }
                mode = 2;
                recipient.clear();
                continue;
            }

            const size_t lt = raw.find("<|", i);
            if (lt == std::string::npos)
            {
                size_t end = raw.size();
                if (end > i && raw[end - 1] == '<')
                    --end;
                if (end > i)
                    buf.append(raw, i, end - i);
                i = end;
                break;
            }
            if (lt > i)
                buf.append(raw, i, lt - i);
            if (starts_at(raw, lt, "<|eom|>"))
            {
                i = lt + 7;
                flush();
                mode = 0;
                recipient.clear();
                continue;
            }
            if (starts_at(raw, lt, "<|eot|>"))
            {
                i = lt + 7;
                flush();
                mode = 0;
                recipient.clear();
                continue;
            }
            if (starts_at(raw, lt, "<|start|>"))
            {
                flush();
                i = lt + 9;
                if (raw.compare(i, 9, "assistant") == 0)
                    i += 9;
                mode = 0;
                recipient.clear();
                continue;
            }
            if (starts_at(raw, lt, "<|message|>"))
            {
                i = lt + 11;
                continue;
            }
            const size_t end = raw.find("|>", lt + 2);
            if (end == std::string::npos)
            {
                i = lt;
                break;
            }
            i = end + 2;
        }
        flush();

        ChatOutput out;
        size_t counter = 0;
        for (auto &seg : segments)
        {
            if (seg.mode == 1)
            {
                out.reasoning += seg.text;
            }
            else if (seg.mode == 2)
            {
                const bool tool_channel =
                    !tools.empty() && !seg.recipient.empty() &&
                    seg.recipient != "user" && seg.recipient != "commentary";
                if (tool_channel)
                {
                    auto calls = parse_atem_invocations(seg.text, tools, counter);
                    out.tool_calls.insert(out.tool_calls.end(), calls.begin(), calls.end());
                }
                else
                {
                    out.content += seg.text;
                }
            }
        }
        if (!tools.empty())
            extract_embedded_atem(out.content, tools, out.tool_calls, counter);
        return out;
    }

    void split_muse_channels(const std::string &raw, std::string &reasoning,
                             std::string &content)
    {
        ChatOutput out = parse_chat_output(raw);
        reasoning = std::move(out.reasoning);
        content = std::move(out.content);
    }

    namespace
    {
        std::string qwen4_effort_label(int strength)
        {
            if (strength <= 0)
                return "off";
            if (strength <= 8)
                return "low";
            if (strength <= 256)
                return "high";
            return "xhigh";
        }

        std::string qwen4_json_text(const nlohmann::ordered_json &v)
        {
            if (v.is_array())
            {
                std::string out = "[";
                for (size_t i = 0; i < v.size(); ++i)
                {
                    if (i)
                        out += ", ";
                    out += qwen4_json_text(v[i]);
                }
                out += "]";
                return out;
            }
            if (v.is_object())
            {
                std::string out = "{";
                size_t i = 0;
                for (auto it = v.begin(); it != v.end(); ++it, ++i)
                {
                    if (i)
                        out += ", ";
                    out += nlohmann::json(it.key()).dump();
                    out += ": ";
                    out += qwen4_json_text(it.value());
                }
                out += "}";
                return out;
            }
            return v.dump();
        }

        std::string qwen4_tools_text(const std::vector<ToolDefinition> &tools)
        {
            if (tools.empty())
                return {};
            std::string out =
                "\n\n# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n";
            for (const auto &tool : tools)
            {
                nlohmann::ordered_json root = nlohmann::ordered_json::object();
                root["type"] = "function";
                nlohmann::ordered_json fn = nlohmann::ordered_json::object();
                fn["name"] = tool.name;
                fn["description"] = tool.description;
                nlohmann::ordered_json params = nlohmann::ordered_json::object();
                if (tool.parameters.is_object())
                {
                    try
                    {
                        params = nlohmann::ordered_json::parse(tool.parameters.dump());
                    }
                    catch (...)
                    {
                        params = nlohmann::ordered_json::object();
                    }
                }
                fn["parameters"] = std::move(params);
                root["function"] = std::move(fn);
                out += qwen4_json_text(root);
                out += "\n";
            }
            out +=
                "</tools>\n\n"
                "If you choose to call a function, use exactly this format:\n"
                "<tool_call>\n"
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>";
            return out;
        }

        std::string qwen4_render_tool_call(const ToolCall &tc)
        {
            nlohmann::ordered_json args = nlohmann::ordered_json::object();
            try
            {
                if (!tc.arguments.empty())
                {
                    const nlohmann::ordered_json parsed =
                        nlohmann::ordered_json::parse(tc.arguments);
                    if (parsed.is_object())
                        args = parsed;
                }
            }
            catch (...)
            {
                args = nlohmann::ordered_json::object();
            }
            std::string out =
                "<tool_call>\n<function=" + escape_special_text(tc.name) + ">\n";
            for (auto it = args.begin(); it != args.end(); ++it)
            {
                out += "<parameter=" + it.key() + ">\n";
                if (it.value().is_string())
                    out += escape_special_text(it.value().get<std::string>());
                else
                    out += qwen4_json_text(it.value());
                out += "\n</parameter>\n";
            }
            out += "</function>\n</tool_call>";
            return out;
        }

        size_t qwen4_holdback(const std::string &text, const char *tag)
        {
            return partial_tag_suffix_len(text, tag);
        }

        std::vector<ToolCall> parse_qwen4_tool_block(
            const std::string &body, const std::vector<ToolDefinition> &tools,
            size_t &counter)
        {
            std::vector<ToolCall> calls;
            size_t pos = 0;
            while (true)
            {
                const size_t f = body.find("<function=", pos);
                if (f == std::string::npos)
                    break;
                const size_t fstart = f + std::strlen("<function=");
                const size_t fend = body.find_first_of(">\r\n", fstart);
                if (fend == std::string::npos)
                    break;
                const std::string name = trim_ws(body.substr(fstart, fend - fstart));
                if (name.empty())
                {
                    pos = fend + 1;
                    continue;
                }
                size_t cursor = body[fend] == '>' ? fend + 1 : fend;
                const size_t close_fn = body.find("</function>", cursor);
                size_t end_fn = close_fn == std::string::npos ? body.size() : close_fn;
                const size_t next_fn = body.find("<function=", cursor);
                if (next_fn != std::string::npos && next_fn < end_fn)
                    end_fn = next_fn;
                nlohmann::json args = nlohmann::json::object();
                size_t p = cursor;
                bool incomplete = false;
                while (p < end_fn)
                {
                    const size_t po = body.find("<parameter", p);
                    if (po == std::string::npos || po >= end_fn)
                        break;
                    const size_t gt = body.find('>', po + std::strlen("<parameter"));
                    if (gt == std::string::npos || gt >= end_fn)
                    {
                        incomplete = true;
                        break;
                    }
                    std::string header =
                        body.substr(po + std::strlen("<parameter"), gt - po - std::strlen("<parameter"));
                    std::string ht = trim_ws(header);
                    std::string key;
                    if (!ht.empty() && ht[0] == '=')
                        key = trim_ws(ht.substr(1));
                    else if (ht.rfind("name=", 0) == 0)
                        key = unescape_attr(extract_quoted_attr(ht, "name"));
                    else
                        key = trim_ws(ht);
                    const size_t vstart = gt + 1;
                    const size_t pclose = body.find("</parameter>", vstart);
                    if (pclose == std::string::npos || pclose > end_fn)
                    {
                        incomplete = true;
                        break;
                    }
                    std::string value = body.substr(vstart, pclose - vstart);
                    if (value.size() >= 2 && value[0] == '\r' && value[1] == '\n')
                        value.erase(0, 2);
                    else if (!value.empty() && value[0] == '\n')
                        value.erase(0, 1);
                    if (value.size() >= 2 && value[value.size() - 2] == '\r' &&
                        value.back() == '\n')
                        value.resize(value.size() - 2);
                    else if (!value.empty() && value.back() == '\n')
                        value.pop_back();
                    if (!key.empty())
                        args[key] = coerce_param_value(
                            value, tool_param_type(tools, name, key));
                    p = pclose + std::strlen("</parameter>");
                }
                if (incomplete && args.empty())
                    break;
                const std::string arguments = args.dump();
                ToolCall call;
                call.id = make_tool_call_id(name, arguments, counter);
                call.name = name;
                call.arguments = arguments;
                calls.push_back(std::move(call));
                ++counter;
                pos = close_fn == std::string::npos ? end_fn : close_fn + std::strlen("</function>");
            }
            return calls;
        }
    } // namespace

    std::string render_qwen4_chat_prompt(const std::vector<ChatMessage> &messages, int strength,
                                         const std::vector<ToolDefinition> &tools)
    {
        if (messages.empty())
            throw std::invalid_argument("messages must not be empty");
        const std::string effort = qwen4_effort_label(strength);
        std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + "." +
                          qwen4_tools_text(tools) + "<|im_end|>\n";
        for (const auto &m : messages)
        {
            if (m.role.empty())
                throw std::invalid_argument("message role must not be empty");
            const std::string role = m.role == "developer" ? "system" : m.role;
            if (role == "system" || role == "user")
            {
                out += "<|im_start|>" + role + "\n" + escape_special_text(m.content) +
                       "<|im_end|>\n";
            }
            else if (role == "assistant")
            {
                const std::string reasoning = trim_ws(escape_special_text(m.reasoning_content));
                const std::string content = trim_ws(escape_special_text(m.content));
                out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content;
                for (const auto &tc : m.tool_calls)
                    out += qwen4_render_tool_call(tc);
                out += "<|im_end|>\n";
            }
            else if (role == "tool")
            {
                out += "<|im_start|>tool\n" + escape_special_text(m.content) +
                       "\n<|im_end|>\n";
            }
            else
            {
                throw std::invalid_argument("Unexpected message role '" + m.role +
                                            "'. Supported roles are system, developer, "
                                            "user, assistant and tool.");
            }
        }
        out += "<|im_start|>assistant\n";
        out += effort == "off" ? "<think></think>" : "<think>";
        return out;
    }

    std::string render_cascade3_chat_prompt(const std::vector<ChatMessage> &messages,
                                            int strength,
                                            const std::vector<ToolDefinition> &tools)
    {
        if (messages.empty())
            throw std::invalid_argument("messages must not be empty");
        std::string out;
        size_t first = 0;
        bool has_system = messages[0].role == "system" || messages[0].role == "developer";
        if (has_system)
        {
            out += "<|im_start|>system\n" + escape_special_text(messages[0].content);
            first = 1;
        }
        else if (!tools.empty())
        {
            out += "<|im_start|>system\n";
            has_system = true;
        }
        if (!tools.empty())
        {
            out += "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto &tool : tools)
            {
                nlohmann::json params = tool.parameters.is_object()
                                            ? nlohmann::json::parse(tool.parameters.dump())
                                            : nlohmann::json::object();
                out += "\n<function>\n<name>" + escape_special_text(tool.name) +
                       "</name>\n<description>" +
                       escape_special_text(trim_ws(tool.description)) +
                       "</description>\n<parameters>";
                if (params.is_object() && params.contains("properties") &&
                    params.at("properties").is_object())
                {
                    for (auto it = params.at("properties").begin();
                         it != params.at("properties").end(); ++it)
                    {
                        const auto &pf = it.value();
                        out += "\n<parameter>\n<name>" + escape_special_text(it.key()) +
                               "</name>";
                        if (pf.is_object() && pf.contains("type") && pf.at("type").is_string())
                            out += "\n<type>" + escape_special_text(pf.at("type")) + "</type>";
                        if (pf.is_object() && pf.contains("description") &&
                            pf.at("description").is_string())
                            out += "\n<description>" +
                                   escape_special_text(trim_ws(pf.at("description"))) +
                                   "</description>";
                        if (pf.is_object() && pf.contains("enum"))
                            out += "\n<enum>" + pf.at("enum").dump() + "</enum>";
                        out += "\n</parameter>";
                    }
                }
                out += "\n</parameters>\n</function>";
            }
            out += "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
                   "following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
                   "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n"
                   "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
                   "specified format: an inner <function=...></function> block must be nested "
                   "within <tool_call></tool_call> XML tags\n- Required parameters MUST be "
                   "specified\n- You may provide optional reasoning for your function call in "
                   "natural language BEFORE the function call, but NOT after\n- If there is no "
                   "function call available, answer the question like normal with your current "
                   "knowledge and do not tell the user about function calls\n</IMPORTANT>";
        }
        if (has_system)
            out += "<|im_end|>\n";

        const bool enable_thinking = strength > 0;
        for (size_t i = first; i < messages.size(); ++i)
        {
            const auto &m = messages[i];
            const std::string role = m.role == "developer" ? "system" : m.role;
            if (role == "system" || role == "user")
            {
                out += "<|im_start|>" + role + "\n" + escape_special_text(m.content) +
                       "<|im_end|>\n";
            }
            else if (role == "assistant")
            {
                std::string content = trim_ws(escape_special_text(m.content));
                const std::string reasoning = trim_ws(escape_special_text(m.reasoning_content));
                if (!reasoning.empty())
                    content = "<think>" + reasoning + "</think>" + content;
                else if (content.find("<think>") == std::string::npos &&
                         content.find("</think>") == std::string::npos)
                    content = "<think></think>" + content;
                out += "<|im_start|>assistant\n" + content;
                for (const auto &tc : m.tool_calls)
                    out += "\n" + qwen4_render_tool_call(tc);
                out += "<|im_end|>\n";
            }
            else if (role == "tool")
            {
                out += "<|im_start|>tool\n<tool_response>\n" + escape_special_text(m.content) +
                       "\n</tool_response>\n<|im_end|>\n";
            }
            else
                throw std::invalid_argument("Unexpected message role '" + m.role + "'.");
        }
        out += "<|im_start|>assistant\n";
        out += enable_thinking ? "<think>" : "<think></think>";
        return out;
    }

    ChatOutput parse_qwen4_chat_output(const std::string &raw,
                                       const std::vector<ToolDefinition> &tools,
                                       bool thinking_on)
    {
        ChatOutput out;
        std::string body;
        if (thinking_on)
        {
            size_t pos = 0;
            if (raw.compare(0, 7, "<think>") == 0)
                pos = 7;
            const size_t close = raw.find("</think>", pos);
            if (close != std::string::npos)
            {
                out.reasoning = raw.substr(pos, close - pos);
                body = raw.substr(close + 8);
            }
            else
            {
                const size_t tc = raw.find("<tool_call>", pos);
                if (tc != std::string::npos)
                {
                    out.reasoning = raw.substr(pos, tc - pos);
                    body = raw.substr(tc);
                }
                else
                {
                    std::string reasoning = raw.substr(pos);
                    const size_t hb = qwen4_holdback(reasoning, "</think>");
                    if (hb)
                        reasoning.resize(reasoning.size() - hb);
                    out.reasoning = std::move(reasoning);
                    return out;
                }
            }
        }
        else
        {
            body = raw;
            if (body.compare(0, 7, "<think>") == 0)
            {
                const size_t close = body.find("</think>");
                if (close != std::string::npos)
                    body = body.substr(close + 8);
                else
                    body.erase(0, 7);
            }
        }

        size_t counter = 0;
        std::string content;
        size_t pos = 0;
        while (pos < body.size())
        {
            const size_t open = body.find("<tool_call>", pos);
            if (open == std::string::npos)
            {
                std::string tail = body.substr(pos);
                const size_t hb = qwen4_holdback(tail, "<tool_call>");
                if (hb)
                    tail.resize(tail.size() - hb);
                content += tail;
                break;
            }
            content += body.substr(pos, open - pos);
            const size_t close = body.find("</tool_call>", open + std::strlen("<tool_call>"));
            if (close == std::string::npos)
                break;
            const std::string block =
                body.substr(open + std::strlen("<tool_call>"),
                            close - open - std::strlen("<tool_call>"));
            auto calls = parse_qwen4_tool_block(block, tools, counter);
            out.tool_calls.insert(out.tool_calls.end(), calls.begin(), calls.end());
            pos = close + std::strlen("</tool_call>");
        }
        out.content = std::move(content);
        return out;
    }

    std::vector<ChatMessage> parse_chat_messages(const nlohmann::json &body)
    {
        if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array())
            throw std::invalid_argument("messages must be an array");
        std::vector<ChatMessage> out;
        for (const auto &m : body.at("messages"))
        {
            if (!m.is_object() || !m.contains("role") || !m.at("role").is_string())
                throw std::invalid_argument("each message needs string role and content");
            const std::string role = m.at("role").get<std::string>();
            if (role.empty())
                throw std::invalid_argument("message role must not be empty");
            const bool has_content = m.contains("content");
            if (!has_content && role != "assistant")
                throw std::invalid_argument("each message needs string role and content");
            std::string content;
            if (has_content)
            {
                const auto &raw_content = m.at("content");
                if (raw_content.is_string())
                {
                    content = raw_content.get<std::string>();
                }
                else if (raw_content.is_array())
                {
                    // OpenAI-compatible clients (e.g. pi) may send content as an array
                    // of content parts; only text parts are supported.
                    for (const auto &part : raw_content)
                    {
                        if (!part.is_object() || !part.contains("type") ||
                            !part.at("type").is_string() ||
                            part.at("type").get<std::string>() != "text" ||
                            !part.contains("text") || !part.at("text").is_string())
                            throw std::invalid_argument(
                                "only text content parts are supported");
                        content += part.at("text").get<std::string>();
                    }
                }
                else if (raw_content.is_null())
                {
                    if (role != "assistant")
                        throw std::invalid_argument(
                            "each message needs string role and content");
                }
                else
                {
                    throw std::invalid_argument(
                        "each message needs string role and content");
                }
            }
            ChatMessage msg;
            msg.role = role;
            msg.content = std::move(content);
            if (role == "assistant")
            {
                if (m.contains("reasoning_content") &&
                    m.at("reasoning_content").is_string())
                    msg.reasoning_content =
                        m.at("reasoning_content").get<std::string>();
                if (m.contains("tool_calls") && !m.at("tool_calls").is_null())
                {
                    const auto &raw_calls = m.at("tool_calls");
                    if (!raw_calls.is_array())
                        throw std::invalid_argument("tool_calls must be an array");
                    size_t index = 0;
                    for (const auto &tc : raw_calls)
                    {
                        if (!tc.is_object() || !tc.contains("function") ||
                            !tc.at("function").is_object() ||
                            !tc.at("function").contains("name") ||
                            !tc.at("function").at("name").is_string())
                            throw std::invalid_argument(
                                "each tool call needs function.name");
                        ToolCall call;
                        if (tc.contains("id") && tc.at("id").is_string())
                            call.id = tc.at("id").get<std::string>();
                        call.name = tc.at("function").at("name").get<std::string>();
                        if (tc.at("function").contains("arguments"))
                        {
                            const auto &args = tc.at("function").at("arguments");
                            if (args.is_string())
                                call.arguments = args.get<std::string>();
                            else if (args.is_object() || args.is_array())
                                call.arguments = args.dump();
                            else if (args.is_null())
                                call.arguments = "{}";
                            else
                                throw std::invalid_argument(
                                    "tool call arguments must be a JSON string");
                        }
                        if (call.arguments.empty())
                            call.arguments = "{}";
                        if (call.id.empty())
                            call.id = make_tool_call_id(call.name, call.arguments, index);
                        msg.tool_calls.push_back(std::move(call));
                        ++index;
                    }
                }
            }
            else if (role == "tool")
            {
                if (m.contains("tool_call_id") && m.at("tool_call_id").is_string())
                    msg.tool_call_id = m.at("tool_call_id").get<std::string>();
                if (m.contains("name") && m.at("name").is_string())
                    msg.name = m.at("name").get<std::string>();
            }
            out.push_back(std::move(msg));
        }
        if (out.empty())
            throw std::invalid_argument("messages must not be empty");
        return out;
    }

} // namespace lajilao::server
