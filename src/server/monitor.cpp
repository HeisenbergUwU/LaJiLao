#include "lajilao/server/monitor.hpp"

#include "lajilao/server/utf8.hpp"

#include <algorithm>
#include <chrono>

namespace lajilao::server
{
    namespace
    {
        constexpr size_t kMaxText = 128u * 1024u;
        constexpr size_t kMaxRecords = 100;

        double epoch_now()
        {
            using namespace std::chrono;
            return duration<double>(system_clock::now().time_since_epoch()).count();
        }

        double mono_now()
        {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        }

        void append_capped(std::string &dst, const std::string &add)
        {
            if (dst.size() >= kMaxText)
                return;
            const size_t room = kMaxText - dst.size();
            dst.append(add.data(), std::min(add.size(), room));
        }
    } // namespace

    std::string MonitorStore::begin(const std::string &method, const std::string &path,
                                    const std::string &model, bool stream, std::string input,
                                    std::string request_json)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record rec;
        ++seq_;
        ++total_requests_;
        const long long ms = static_cast<long long>(epoch_now() * 1000.0);
        rec.id = "req-" + std::to_string(ms) + "-" + std::to_string(seq_);
        rec.method = method;
        rec.path = path;
        rec.model = model;
        rec.stream = stream;
        rec.state = "queued";
        rec.started_at = epoch_now();
        rec.start_mono = mono_now();
        rec.input = std::move(input);
        if (rec.input.size() > kMaxText)
            rec.input.resize(kMaxText);
        rec.request = std::move(request_json);
        if (rec.request.size() > kMaxText)
            rec.request.resize(kMaxText);
        records_.push_front(std::move(rec));
        while (records_.size() > kMaxRecords)
            records_.pop_back();
        return records_.front().id;
    }

    MonitorStore::Record *MonitorStore::find_locked(const std::string &id)
    {
        for (auto &rec : records_)
            if (rec.id == id)
                return &rec;
        return nullptr;
    }

    const MonitorStore::Record *MonitorStore::find_locked(const std::string &id) const
    {
        for (const auto &rec : records_)
            if (rec.id == id)
                return &rec;
        return nullptr;
    }

    void MonitorStore::mark_started(const std::string &id)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec)
            return;
        rec->queued_at_mono = mono_now();
        if (rec->state == "queued")
        {
            rec->state = "loading";
            rec->phase = "loading";
        }
    }

    void MonitorStore::set_phase(const std::string &id, const std::string &phase,
                                 int prompt_tokens, int completion_tokens,
                                 int prefill_done_tokens)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec)
            return;
        const double now = mono_now();
        if (!phase.empty())
        {
            rec->phase = phase;
            if (rec->state != "completed" && rec->state != "error")
                rec->state = phase;
        }
        if (phase == "prefill" && rec->prefill_start_mono < 0.0)
        {
            rec->prefill_start_mono = now;
            rec->prefill_start_done_tokens =
                prefill_done_tokens >= 0 ? prefill_done_tokens : 0;
            rec->prefill_done_tokens = rec->prefill_start_done_tokens;
            if (prompt_tokens > 0)
                rec->prefill_total_tokens = prompt_tokens;
        }
        else if (phase == "decode" && rec->prefill_start_mono > 0.0 &&
                 rec->prefill_end_mono < 0.0)
        {
            rec->prefill_end_mono = now;
            if (rec->prefill_total_tokens <= 0 && prompt_tokens > 0)
                rec->prefill_total_tokens = prompt_tokens;
            if (rec->prefill_done_tokens < rec->prefill_total_tokens)
                rec->prefill_done_tokens = rec->prefill_total_tokens;
        }
        if (phase == "decode" && rec->first_token_at_mono < 0.0)
            rec->first_token_at_mono = now;
        if (!rec->usage.is_object())
            rec->usage = nlohmann::json::object();
        if (prompt_tokens > 0)
            rec->usage["prompt_tokens"] = prompt_tokens;
        if (completion_tokens >= 0)
            rec->usage["completion_tokens"] = completion_tokens;
        if (rec->usage.contains("prompt_tokens") && rec->usage.contains("completion_tokens"))
            rec->usage["total_tokens"] = rec->usage["prompt_tokens"].get<int64_t>() +
                                         rec->usage["completion_tokens"].get<int64_t>();
    }

    void MonitorStore::set_prefill_progress(const std::string &id, int done_tokens,
                                            int total_tokens, bool baseline)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec)
            return;
        const double now = mono_now();
        if (total_tokens > 0)
            rec->prefill_total_tokens = total_tokens;
        if (baseline || rec->prefill_start_mono < 0.0)
        {
            rec->prefill_start_mono = now;
            rec->prefill_start_done_tokens = std::max(0, done_tokens);
            rec->prefill_done_tokens = rec->prefill_start_done_tokens;
            if (rec->prefill_total_tokens <= 0)
                rec->prefill_total_tokens = std::max(0, total_tokens);
            return;
        }
        rec->prefill_done_tokens = std::max(rec->prefill_done_tokens, done_tokens);
        if (rec->prefill_total_tokens > 0)
            rec->prefill_done_tokens =
                std::min(rec->prefill_done_tokens, rec->prefill_total_tokens);
    }

    void MonitorStore::mark_first_token(const std::string &id)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec)
            return;
        if (rec->first_token_at_mono < 0.0)
            rec->first_token_at_mono = mono_now();
        if (rec->state == "queued" || rec->state == "loading" || rec->state == "prefill")
        {
            rec->state = "decode";
            rec->phase = "decode";
        }
    }

    void MonitorStore::append_reasoning(const std::string &id, const std::string &delta)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec || delta.empty())
            return;
        append_capped(rec->reasoning, delta);
        if (rec->first_token_at_mono < 0.0)
            rec->first_token_at_mono = mono_now();
        if (rec->state == "queued" || rec->state == "loading" || rec->state == "prefill")
        {
            rec->state = "decode";
            rec->phase = "decode";
        }
    }

    void MonitorStore::append_output(const std::string &id, const std::string &delta)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec || delta.empty())
            return;
        append_capped(rec->output, delta);
        if (rec->first_token_at_mono < 0.0)
            rec->first_token_at_mono = mono_now();
        if (rec->state == "queued" || rec->state == "loading" || rec->state == "prefill")
        {
            rec->state = "decode";
            rec->phase = "decode";
        }
    }

    void MonitorStore::finish(const std::string &id, int http_status,
                              const nlohmann::json &usage, const std::string &finish_reason,
                              const std::string &output, const std::string &response,
                              const std::string &error)
    {
        std::lock_guard<std::mutex> lock(mu_);
        Record *rec = find_locked(id);
        if (!rec)
            return;
        rec->finished_at_mono = mono_now();
        if (rec->prefill_start_mono > 0.0 && rec->prefill_end_mono < 0.0)
        {
            rec->prefill_end_mono = rec->finished_at_mono;
            if (error.empty() && rec->prefill_total_tokens > 0 &&
                rec->prefill_done_tokens < rec->prefill_total_tokens)
                rec->prefill_done_tokens = rec->prefill_total_tokens;
        }
        rec->http_status = http_status;
        rec->state = error.empty() ? "completed" : "error";
        if (!finish_reason.empty())
            rec->finish_reason = finish_reason;
        if (!usage.is_null() && !usage.empty())
            rec->usage = usage;
        if (!output.empty())
        {
            rec->output.clear();
            rec->output = output.size() > kMaxText ? output.substr(0, kMaxText) : output;
        }
        rec->response = response.size() > kMaxText ? response.substr(0, kMaxText) : response;
        rec->error = error;
    }

    nlohmann::json MonitorStore::record_json(const Record &r, double now_mono, bool detail)
    {
        const double end = r.finished_at_mono > 0.0 ? r.finished_at_mono : now_mono;
        const double wall = std::max(0.0, end - r.start_mono);
        nlohmann::json json;
        json["id"] = r.id;
        json["method"] = r.method;
        json["path"] = r.path;
        json["model"] = r.model;
        json["stream"] = r.stream;
        json["state"] = r.state;
        json["phase"] = r.phase;
        json["http_status"] = r.http_status;
        json["started_at"] = r.started_at;
        json["wallclock_s"] = wall;
        if (r.queued_at_mono > 0.0)
            json["queue_s"] = std::max(0.0, r.queued_at_mono - r.start_mono);
        if (r.first_token_at_mono > 0.0)
            json["first_token_s"] = std::max(0.0, r.first_token_at_mono - r.start_mono);
        if (r.prefill_start_mono > 0.0)
        {
            const bool finished = r.prefill_end_mono > 0.0;
            const double prefill_end = finished ? r.prefill_end_mono : now_mono;
            const double prefill_elapsed =
                std::max(0.0, prefill_end - r.prefill_start_mono);
            int total = r.prefill_total_tokens;
            if (total <= 0 && r.usage.is_object() && r.usage.contains("prompt_tokens") &&
                r.usage["prompt_tokens"].is_number())
                total = r.usage["prompt_tokens"].get<int>();
            int done = r.prefill_done_tokens;
            if (finished && r.state == "completed" && total > 0 && done < total)
                done = total;
            const double work = std::max(0, done - r.prefill_start_done_tokens);
            json["prefill_elapsed_s"] = prefill_elapsed;
            json["prefill_done_tokens"] = done;
            json["prefill_total_tokens"] = total;
            json["prefill_tokens"] = work;
            if (prefill_elapsed > 1e-9 && work > 0.0)
            {
                json["prefill_speed_tps"] = work / prefill_elapsed;
                if (finished)
                    json["prefill_tps"] = work / prefill_elapsed;
            }
            if (finished)
                json["prefill_s"] = prefill_elapsed;
        }
        json["finish_reason"] = r.finish_reason;
        json["usage"] = r.usage;
        json["output_length"] = r.output.size();
        json["reasoning_length"] = r.reasoning.size();
        json["response_format"] = r.stream ? "SSE stream" : "JSON";
        if (!r.error.empty())
            json["error"] = utf8_sanitize(r.error);
        if (detail)
        {
            json["input"] = utf8_sanitize(r.input);
            json["reasoning"] = utf8_sanitize(r.reasoning);
            json["output"] = utf8_sanitize(r.output);
            json["request"] = utf8_sanitize(r.request);
            json["response"] = utf8_sanitize(r.response);
        }
        return json;
    }

    nlohmann::json MonitorStore::list_summary() const
    {
        std::lock_guard<std::mutex> lock(mu_);
        const double now = mono_now();
        nlohmann::json list = nlohmann::json::array();
        for (const auto &rec : records_)
            list.push_back(record_json(rec, now, false));
        return list;
    }

    nlohmann::json MonitorStore::get(const std::string &id) const
    {
        std::lock_guard<std::mutex> lock(mu_);
        const Record *rec = find_locked(id);
        if (!rec)
            return nullptr;
        return record_json(*rec, mono_now(), true);
    }

    nlohmann::json MonitorStore::summary() const
    {
        std::lock_guard<std::mutex> lock(mu_);
        const double now = mono_now();
        uint64_t active = 0, completed = 0, errors = 0;
        uint64_t queued = 0, loading = 0, prefill = 0, decode = 0;
        uint64_t prompt_tokens = 0, completion_tokens = 0;
        double total_wall = 0.0, total_ttft = 0.0;
        double decode_tokens = 0.0, decode_ms = 0.0;
        double prefill_tokens = 0.0, prefill_ms = 0.0;
        uint64_t wall_n = 0, ttft_n = 0;
        for (const auto &rec : records_)
        {
            const bool is_active =
                rec.state == "queued" || rec.state == "loading" || rec.state == "prefill" ||
                rec.state == "decode";
            if (is_active)
            {
                ++active;
                if (rec.state == "queued")
                    ++queued;
                else if (rec.state == "loading")
                    ++loading;
                else if (rec.state == "prefill")
                    ++prefill;
                else
                    ++decode;
            }
            else if (rec.state == "error")
                ++errors;
            else
                ++completed;
            if (rec.usage.is_object())
            {
                if (rec.usage.contains("prompt_tokens") && rec.usage["prompt_tokens"].is_number())
                    prompt_tokens += rec.usage["prompt_tokens"].get<uint64_t>();
                if (rec.usage.contains("completion_tokens") &&
                    rec.usage["completion_tokens"].is_number())
                    completion_tokens += rec.usage["completion_tokens"].get<uint64_t>();
            }
            if (!is_active)
            {
                const double end = rec.finished_at_mono > 0.0 ? rec.finished_at_mono : now;
                const double wall = std::max(0.0, end - rec.start_mono);
                total_wall += wall;
                ++wall_n;
                if (rec.state == "completed" && rec.prefill_start_mono > 0.0 &&
                    rec.prefill_end_mono > rec.prefill_start_mono)
                {
                    int total = rec.prefill_total_tokens;
                    if (total <= 0 && rec.usage.is_object() &&
                        rec.usage.contains("prompt_tokens") &&
                        rec.usage["prompt_tokens"].is_number())
                        total = rec.usage["prompt_tokens"].get<int>();
                    int done = rec.prefill_done_tokens;
                    if (total > 0 && done < total)
                        done = total;
                    const double work =
                        static_cast<double>(std::max(0, done - rec.prefill_start_done_tokens));
                    if (work > 0.0)
                    {
                        prefill_tokens += work;
                        prefill_ms += (rec.prefill_end_mono - rec.prefill_start_mono) * 1000.0;
                    }
                }
                if (rec.first_token_at_mono > 0.0)
                {
                    const double ttft = std::max(0.0, rec.first_token_at_mono - rec.start_mono);
                    total_ttft += ttft;
                    ++ttft_n;
                    if (rec.usage.is_object() &&
                        rec.usage.contains("completion_tokens") &&
                        rec.usage["completion_tokens"].is_number())
                    {
                        const double n = rec.usage["completion_tokens"].get<double>();
                        if (n >= 2 && wall > ttft)
                        {
                            decode_tokens += n;
                            decode_ms += (wall - ttft) * 1000.0;
                        }
                    }
                }
            }
        }
        nlohmann::json out;
        out["total_requests"] = total_requests_;
        out["retained"] = records_.size();
        out["active"] = active;
        out["completed"] = completed;
        out["errors"] = errors;
        out["states"] = {{"queued", queued},
                         {"loading", loading},
                         {"prefill", prefill},
                         {"decode", decode},
                         {"completed", completed},
                         {"error", errors}};
        out["prompt_tokens"] = prompt_tokens;
        out["completion_tokens"] = completion_tokens;
        out["total_tokens"] = prompt_tokens + completion_tokens;
        out["average_wall_s"] = wall_n ? total_wall / static_cast<double>(wall_n) : 0.0;
        out["average_ttft_s"] = ttft_n ? total_ttft / static_cast<double>(ttft_n) : 0.0;
        out["average_decode_tps"] = decode_ms > 0.0 ? decode_tokens / (decode_ms / 1000.0) : 0.0;
        out["average_prefill_tps"] = prefill_ms > 0.0 ? prefill_tokens / (prefill_ms / 1000.0)
                                                      : 0.0;
        return out;
    }

    nlohmann::json MonitorStore::current_inference() const
    {
        std::lock_guard<std::mutex> lock(mu_);
        const double now = mono_now();
        nlohmann::json out;
        out["active"] = false;
        out["phase"] = "idle";
        out["request_id"] = nullptr;
        out["model"] = nullptr;
        out["prompt_tokens"] = 0;
        out["completion_tokens"] = 0;
        out["elapsed_s"] = 0.0;
        out["first_token_s"] = nullptr;
        out["speed_tps"] = nullptr;
        out["prefill_elapsed_s"] = 0.0;
        out["prefill_done_tokens"] = 0;
        out["prefill_total_tokens"] = 0;
        out["prefill_tokens"] = 0;
        out["prefill_speed_tps"] = nullptr;
        out["prefill_finished"] = false;
        for (const auto &rec : records_)
        {
            const bool is_active =
                rec.state == "queued" || rec.state == "loading" || rec.state == "prefill" ||
                rec.state == "decode";
            if (!is_active)
                continue;
            const double elapsed = std::max(0.0, now - rec.start_mono);
            out["active"] = true;
            out["phase"] = rec.state;
            out["request_id"] = rec.id;
            out["model"] = rec.model;
            if (rec.usage.is_object())
            {
                out["prompt_tokens"] = rec.usage.value("prompt_tokens", 0);
                out["completion_tokens"] = rec.usage.value("completion_tokens", 0);
            }
            out["elapsed_s"] = elapsed;
            if (rec.prefill_start_mono > 0.0)
            {
                const bool prefill_finished = rec.prefill_end_mono > 0.0;
                const double prefill_end = prefill_finished ? rec.prefill_end_mono : now;
                const double prefill_elapsed =
                    std::max(0.0, prefill_end - rec.prefill_start_mono);
                int total = rec.prefill_total_tokens;
                if (total <= 0 && rec.usage.is_object())
                    total = rec.usage.value("prompt_tokens", 0);
                int done = rec.prefill_done_tokens;
                if (prefill_finished && total > 0 && done < total)
                    done = total;
                const double work =
                    static_cast<double>(std::max(0, done - rec.prefill_start_done_tokens));
                out["prefill_elapsed_s"] = prefill_elapsed;
                out["prefill_done_tokens"] = done;
                out["prefill_total_tokens"] = total;
                out["prefill_tokens"] = static_cast<int>(work);
                out["prefill_finished"] = prefill_finished;
                if (prefill_elapsed > 1e-9 && work > 0.0)
                    out["prefill_speed_tps"] = work / prefill_elapsed;
            }
            if (rec.first_token_at_mono > 0.0)
            {
                const double ttft = std::max(0.0, rec.first_token_at_mono - rec.start_mono);
                out["first_token_s"] = ttft;
                if (rec.state == "decode" && rec.usage.is_object())
                {
                    const double n = rec.usage.value("completion_tokens", 0);
                    const double decode_s = std::max(1e-6, now - rec.first_token_at_mono);
                    if (n >= 1.0)
                        out["speed_tps"] = n / decode_s;
                }
            }
            break;
        }
        return out;
    }

} // namespace lajilao::server
