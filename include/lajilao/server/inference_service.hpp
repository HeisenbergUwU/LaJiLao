#pragma once

#include "lajilao/core/tokenizer.hpp"
#include "lajilao/models/cascade3/cascade3.hpp"
#include "lajilao/models/glimmer_1_5/glimmer.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_duplex.hpp"
#include "lajilao/models/qwen4/qwen4.hpp"
#include "lajilao/server/chat_template.hpp"
#include "lajilao/server/job_queue.hpp"
#include "lajilao/server/model_config.hpp"
#include "lajilao/server/openai.hpp"

#include "lajilao/server/model_cache.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lajilao::server
{

    struct GenerationOutput
    {
        std::string text = {};
        std::string finish_reason = "stop";
        int completion_tokens = 0;
        int prompt_tokens = 0;
        std::string reasoning = {};
        std::vector<ToolCall> tool_calls = {};
        int cached_tokens = 0; // prompt tokens served from prefix KV cache
    };

    struct GenerationEvent
    {
        enum class Type
        {
            Started,
            Phase,
            PrefillProgress,
            Reasoning,
            Delta,
            Done,
            Error
        };
        Type type = Type::Delta;
        std::string data; // delta text or error message
        std::string phase;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        int prefill_done_tokens = -1;
        int prefill_total_tokens = 0;
        bool prefill_baseline = false;
        GenerationOutput output;
        int http_status = 500;
    };

    // Per-request streaming channel between the inference worker and the
    // connection thread.
    class GenerationHandle
    {
    public:
        void start();
        void set_phase(std::string phase, int prompt_tokens = 0, int completion_tokens = 0,
                       int prefill_done_tokens = -1);
        void set_prefill_progress(int done_tokens, int total_tokens, bool baseline = false);
        void push_reasoning(std::string delta);
        void push_delta(std::string delta);
        void finish(GenerationOutput output);
        void fail(std::string message, int http_status = 500);

        // Blocks until an event is available. Returns false after the stream closed
        // and all events were consumed.
        bool pop_event(GenerationEvent &out);
        // Waits up to timeout_ms for an event. Returns false on timeout or close.
        bool try_pop_event(GenerationEvent &out, int timeout_ms);
        bool is_closed() const;

        void cancel() { cancelled_.store(true); }
        bool cancelled() const { return cancelled_.load(); }

    private:
        void push_event(GenerationEvent ev, bool close);

        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<GenerationEvent> events_;
        bool closed_ = false;
        std::atomic<bool> cancelled_{false};
    };

    struct DuplexUnitResult
    {
        models::minicpm_o::DuplexUnitOutput output;
        std::string error;
        int http_status = 500;
        bool ok = false;
    };

    // Per-unit full-duplex request handle between an HTTP connection and
    // the inference worker.
    class DuplexHandle
    {
    public:
        void finish(DuplexUnitResult result);
        void fail(std::string message, int http_status = 500);
        // Waits up to timeout_ms. Returns false on timeout; returns true once
        // a result (success or error) is available.
        bool wait(DuplexUnitResult &out, int timeout_ms);
        void cancel() { cancelled_.store(true); }
        bool cancelled() const { return cancelled_.load(); }

    private:
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        bool done_ = false;
        DuplexUnitResult result_;
        std::atomic<bool> cancelled_{false};
    };

    // One resident model. Plain holder: exactly one backend pointer is non-null;
    // no virtual interface or shared chat abstraction is layered on top.
    struct ServerModel
    {
        std::string backend;
        std::unique_ptr<models::glimmer_1_5::GlimmerModel> glimmer;
        std::unique_ptr<models::qwen4::Model> qwen4;
        std::unique_ptr<Tokenizer> qwen4_tokenizer;
        std::unique_ptr<models::cascade3::Model> cascade3;
        std::unique_ptr<Tokenizer> cascade3_tokenizer;
        std::unique_ptr<models::minicpm_o::DuplexSession> minicpm_o;
        // Session id whose reset() has already been applied to minicpm_o.
        std::string duplex_session_id;
    };

    struct ServiceStatus
    {
        std::string loaded_model;
        std::string default_model;
        size_t queued = 0;
    };

    class QueueFullError : public std::runtime_error
    {
    public:
        explicit QueueFullError(const std::string &message) : std::runtime_error(message) {}
    };

    class InferenceService
    {
    public:
        explicit InferenceService(const ModelsConfig &config);
        ~InferenceService();

        InferenceService(const InferenceService &) = delete;
        InferenceService &operator=(const InferenceService &) = delete;

        bool has_model(const std::string &model_name) const;
        const std::vector<ModelSpec> &model_specs() const { return config_.models; }
        const ModelSpec *model_spec(const std::string &model_name) const
        {
            return config_.find(model_name);
        }
        const std::string &default_model() const { return config_.default_model; }
        // Resolves and caches the model's chat-template codec once (feature
        // detection on the template source, never Jinja interpretation).
        ChatTemplateCodec chat_template_codec(const std::string &model_name) const;
        ServiceStatus status() const;

        // Queues a generation request with raw prompt text. The single worker
        // ensures the requested model is resident (unloading the previous model
        // first), tokenizes, and runs requests in FIFO order because the model
        // owns one sequence/KV state.
        std::shared_ptr<GenerationHandle> submit(const std::string &model_name,
                                                 std::string prompt_text, bool chat,
                                                 GenerationParams params);

        // Opens a stateful full-duplex session for a MiniCPM-o model. Only one
        // session is active at a time; opening a new one invalidates the old id.
        std::string open_duplex_session(const std::string &model_name);
        void close_duplex_session(const std::string &session_id);
        // Queues one 1-second 16 kHz mono PCM16 unit on the single inference
        // worker so it cannot race text generation or model switching.
        std::shared_ptr<DuplexHandle> submit_duplex_unit(const std::string &session_id,
                                                         std::vector<int16_t> pcm,
                                                         float speak_threshold,
                                                         int max_speak_tokens);

        // Cancels one request and immediately drops it from the pending FIFO queue
        // if the worker has not started it yet.
        void cancel(const std::shared_ptr<GenerationHandle> &handle);
        void cancel_all();
        void stop();

        static constexpr size_t kMaxOutstandingRequests = 256;

    private:
        struct DuplexSessionState
        {
            std::string id;
            std::string model_name;
            std::atomic<bool> active{true};
        };

        void run_job(std::shared_ptr<GenerationHandle> handle, std::string model_name,
                     std::string prompt_text, bool chat, GenerationParams params);
        void run_duplex_job(std::shared_ptr<DuplexHandle> handle,
                            std::shared_ptr<DuplexSessionState> session,
                            std::vector<int16_t> pcm, float speak_threshold,
                            int max_speak_tokens);

        ModelsConfig config_;
        ModelCache<ServerModel> cache_;
        SerialJobQueue queue_;
        mutable std::mutex status_mu_;
        mutable std::mutex chat_template_mu_;
        mutable std::unordered_map<std::string, ChatTemplateCodec> chat_template_cache_;
        std::string loaded_model_;
        std::atomic<bool> stopping_{false};
        std::mutex handles_mu_;
        std::vector<std::weak_ptr<GenerationHandle>> active_handles_;
        mutable std::mutex duplex_mu_;
        std::shared_ptr<DuplexSessionState> duplex_session_;
        uint64_t duplex_next_id_ = 1;
        std::mutex duplex_handles_mu_;
        std::vector<std::weak_ptr<DuplexHandle>> active_duplex_handles_;
    };

} // namespace lajilao::server
