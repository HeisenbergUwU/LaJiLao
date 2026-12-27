#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace lajilao::server
{

    // In-memory last-100 request log exposed by /api/requests for the web monitor.
    class MonitorStore
    {
    public:
        std::string begin(const std::string &method, const std::string &path,
                          const std::string &model, bool stream, std::string input,
                          std::string request_json);
        void mark_started(const std::string &id);
        void set_phase(const std::string &id, const std::string &phase, int prompt_tokens,
                       int completion_tokens, int prefill_done_tokens = -1);
        void set_prefill_progress(const std::string &id, int done_tokens, int total_tokens,
                                  bool baseline = false);
        void mark_first_token(const std::string &id);
        void append_reasoning(const std::string &id, const std::string &delta);
        void append_output(const std::string &id, const std::string &delta);
        void finish(const std::string &id, int http_status, const nlohmann::json &usage,
                    const std::string &finish_reason, const std::string &output,
                    const std::string &response, const std::string &error);

        nlohmann::json list_summary() const;
        nlohmann::json get(const std::string &id) const;
        nlohmann::json summary() const;
        nlohmann::json current_inference() const;

    private:
        struct Record
        {
            std::string id;
            std::string method;
            std::string path;
            std::string model;
            bool stream = false;
            std::string state = "queued";
            std::string phase = "queued";
            int http_status = 0;
            double started_at = 0.0;
            double start_mono = 0.0;
            double queued_at_mono = -1.0;
            double first_token_at_mono = -1.0;
            double finished_at_mono = -1.0;
            double prefill_start_mono = -1.0;
            double prefill_end_mono = -1.0;
            int prefill_start_done_tokens = 0;
            int prefill_done_tokens = 0;
            int prefill_total_tokens = 0;
            std::string input;
            std::string reasoning;
            std::string output;
            std::string request;
            std::string response;
            std::string finish_reason;
            std::string error;
            nlohmann::json usage;
        };

        Record *find_locked(const std::string &id);
        const Record *find_locked(const std::string &id) const;
        static nlohmann::json record_json(const Record &r, double now_mono, bool detail);

        mutable std::mutex mu_;
        std::deque<Record> records_;
        uint64_t seq_ = 0;
        uint64_t total_requests_ = 0;
    };

} // namespace lajilao::server
