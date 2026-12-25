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

    std::string apply_stop_sequence(const std::string &text,
                                    const std::vector<std::string> &stop, bool *stopped)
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
        if (best != std::string::npos)
        {
            if (stopped)
                *stopped = true;
            return text.substr(0, best);
        }
        if (stopped)
            *stopped = false;
        return text;
    }

    size_t stream_emit_limit(const std::string &text, const std::vector<std::string> &stop,
                             bool *stopped)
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

    void split_muse_channels(const std::string &raw, std::string &reasoning,
                             std::string &content)
    {
        reasoning.clear();
        content.clear();
        const std::string start = "<|start|>";
        const std::string message = "<|message|>";
        const std::string eom = "<|eom|>";
        const std::string eot = "<|eot|>";
        auto starts = [&](size_t pos, const std::string &s) {
            return pos <= raw.size() && raw.size() - pos >= s.size() &&
                   raw.compare(pos, s.size(), s) == 0;
        };
        auto is_prefix = [&](size_t pos, const std::string &s) {
            const size_t n = raw.size() - pos;
            return n < s.size() && s.compare(0, n, raw, pos, n) == 0;
        };
        auto trim = [](std::string s) {
            size_t b = 0, e = s.size();
            while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n'))
                ++b;
            while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                             s[e - 1] == '\n'))
                --e;
            return s.substr(b, e - b);
        };

        size_t i = 0;
        int mode = 0; // 0 = lead/channel header, 1 = reasoning, 2 = content
        while (i < raw.size())
        {
            if (mode == 0)
            {
                if (starts(i, start))
                {
                    i += start.size();
                    if (raw.compare(i, 9, "assistant") == 0)
                        i += 9;
                    continue;
                }
                if (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n')
                {
                    ++i;
                    continue;
                }
                if (starts(i, eom) || starts(i, eot))
                {
                    i += starts(i, eom) ? eom.size() : eot.size();
                    continue;
                }
                if (starts(i, message))
                {
                    i += message.size();
                    continue;
                }
                if (raw.compare(i, 2, "to") == 0 || is_prefix(i, "to="))
                {
                    if (is_prefix(i, "to="))
                        break;
                    if (starts(i, "to="))
                    {
                        const size_t gt = raw.find(message, i + 3);
                        if (gt == std::string::npos)
                        {
                            if (raw.size() - i <= 256)
                                break;
                            mode = 2;
                            continue;
                        }
                        const std::string recipient = trim(raw.substr(i + 3, gt - i - 3));
                        i = gt + message.size();
                        mode = (recipient == "self") ? 1 : 2;
                        continue;
                    }
                }
                if (raw[i] == '<' && is_prefix(i, "<|"))
                    break;
                if (raw[i] == '<' && starts(i, "<|"))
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
                    for (const auto &m : {start, message, eom, eot})
                        if (is_prefix(i, m))
                            prefix = true;
                    if (prefix)
                        break;
                }
                mode = 2;
                continue;
            }

            const size_t lt = raw.find("<|", i);
            if (lt == std::string::npos)
            {
                size_t end = raw.size();
                if (end > i && raw[end - 1] == '<')
                    --end;
                if (end > i)
                    (mode == 1 ? reasoning : content).append(raw, i, end - i);
                i = end;
                break;
            }
            if (lt > i)
                (mode == 1 ? reasoning : content).append(raw, i, lt - i);
            if (starts(lt, eom))
            {
                i = lt + eom.size();
                mode = 0;
            }
            else if (starts(lt, eot))
            {
                i = lt + eot.size();
                mode = 0;
            }
            else if (starts(lt, start))
            {
                i = lt + start.size();
                if (raw.compare(i, 9, "assistant") == 0)
                    i += 9;
                mode = 0;
            }
            else if (starts(lt, message))
            {
                i = lt + message.size();
            }
            else
            {
                const size_t end = raw.find("|>", lt + 2);
                if (end == std::string::npos)
                {
                    i = lt;
                    break;
                }
                i = end + 2;
            }
        }
    }

    int32_t sample_token(const std::vector<float> &logits, float temperature, float top_p,
                         std::mt19937_64 &rng)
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

        double cumulative = 0.0;
        size_t kept = 0;
        for (; kept < candidates.size(); ++kept)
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
        }
        if (body.contains("top_p"))
        {
            const auto &v = body.at("top_p");
            if (!v.is_number())
                throw std::invalid_argument("top_p must be a number");
            p.top_p = v.get<float>();
            if (!std::isfinite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f)
                throw std::invalid_argument("top_p must be in (0, 1]");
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
            const size_t max_len = std::min(content.size(), open.size() - 1);
            for (size_t len = max_len; len >= 1; --len)
            {
                if (content.compare(content.size() - len, len, open, 0, len) == 0)
                {
                    content.erase(content.size() - len);
                    break;
                }
            }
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
