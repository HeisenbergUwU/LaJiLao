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
        for (const auto &m : messages)
        {
            if (m.role.empty())
                throw std::invalid_argument("message role must not be empty");
            if (m.role == "assistant")
                out += "<|start|>" + m.role + "<|message|>";
            else
                out += "<|start|>" + m.role + "<|message|>";
            out += escape_special_text(m.content);
            out += "<|eot|>";
        }
        out += "<|start|>assistant";
        return out;
    }

    std::string muse_system_prompt(int strength)
    {
        std::time_t now = std::time(nullptr);
        char date_buf[32] = "2026-01-01";
        if (const std::tm *tm = std::localtime(&now))
            std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%d", tm);
        std::ostringstream s;
        s << "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
          << "Knowledge cutoff: 2026-02-28.\n\n"
          << "Current date: " << date_buf << ".\n\n"
          << "Reasoning strength: " << strength << ".\n\n";
        if (strength <= 0)
            s << "Answer directly in the \"user\" channel. Do not use the \"self\" reasoning channel.\n\n";
        s << "Use the appropriate recipient for each message:\n\n"
          << "- \"self\": private reasoning and tool planning.\n"
          << "- \"commentary\": user-visible intermediate updates while the assistant will continue "
             "working, including messages sent to the user before or between tool calls.\n"
          << "- \"user\": messages that end the assistant turn, such as a completed response or "
             "clarification question that waits for the user's reply; do not use for pre-tool "
             "updates or partial responses.\n\n"
          << "# Valid recipients: \"self\", \"commentary\", \"user\".";
        return s.str();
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
        if (body.contains("max_tokens"))
        {
            const auto &v = body.at("max_tokens");
            if (!v.is_number_integer())
                throw std::invalid_argument("max_tokens must be an integer");
            const long long n = v.get<long long>();
            if (n <= 0 || n > 1000000)
                throw std::invalid_argument("max_tokens must be positive");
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

    std::vector<ChatMessage> parse_chat_messages(const nlohmann::json &body)
    {
        if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array())
            throw std::invalid_argument("messages must be an array");
        std::vector<ChatMessage> out;
        for (const auto &m : body.at("messages"))
        {
            if (!m.is_object() || !m.contains("role") || !m.at("role").is_string() ||
                !m.contains("content") || !m.at("content").is_string())
                throw std::invalid_argument("each message needs string role and content");
            out.push_back(ChatMessage{m.at("role").get<std::string>(),
                                      m.at("content").get<std::string>()});
        }
        if (out.empty())
            throw std::invalid_argument("messages must not be empty");
        return out;
    }

} // namespace lajilao::server
