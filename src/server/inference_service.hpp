#pragma once

#include "lajilao/models/glimmer_1_5/glimmer.hpp"
#include "lajilao/server/job_queue.hpp"
#include "lajilao/server/model_config.hpp"
#include "lajilao/server/openai.hpp"

#include "model_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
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
        GenerationOutput output;
        int http_status = 500;
    };

    // Per-request streaming channel between the inference worker and the
    // connection thread.
    class GenerationHandle
    {
    public:
        void start();
        void set_phase(std::string phase, int prompt_tokens = 0, int completion_tokens = 0);
        void push_reasoning(std::string delta);
        void push_delta(std::string delta);
        void finish(GenerationOutput output);
        void fail(std::string message, int http_status = 500);

        // Blocks until an event is available. Returns false after the stream closed
        // and all events were consumed.
        bool pop_event(GenerationEvent &out);

        void cancel() { cancelled_.store(true); }
        bool cancelled() const { return cancelled_.load(); }

    private:
        std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<GenerationEvent> events_;
        bool closed_ = false;
        std::atomic<bool> cancelled_{false};
    };

    struct ServiceStatus
    {
        std::string loaded_model;
        std::string default_model;
        size_t queued = 0;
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
        const std::string &default_model() const { return config_.default_model; }
        ServiceStatus status() const;

        // Queues a generation request with raw prompt text. The single worker
        // ensures the requested model is resident (unloading the previous model
        // first), tokenizes, and runs requests in FIFO order because the model
        // owns one sequence/KV state.
        std::shared_ptr<GenerationHandle> submit(const std::string &model_name,
                                                 std::string prompt_text, bool chat,
                                                 GenerationParams params);

        void cancel_all();
        void stop();

    private:
        void run_job(std::shared_ptr<GenerationHandle> handle, std::string model_name,
                     std::string prompt_text, bool chat, GenerationParams params);

        ModelsConfig config_;
        ModelCache<models::glimmer_1_5::GlimmerModel> cache_;
        SerialJobQueue queue_;
        mutable std::mutex status_mu_;
        std::string loaded_model_;
        std::atomic<bool> stopping_{false};
        std::mutex handles_mu_;
        std::vector<std::weak_ptr<GenerationHandle>> active_handles_;
    };

} // namespace lajilao::server
