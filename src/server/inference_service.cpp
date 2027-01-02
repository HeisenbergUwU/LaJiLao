#include "lajilao/server/inference_service.hpp"

#include "lajilao/core/tokenizer.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_audio.hpp"
#include "lajilao/server/utf8.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace lajilao::server
{
    namespace
    {
        bool is_stop_token(int32_t token, int32_t eos1, int32_t eos2, int32_t eot)
        {
            return token == eos1 || token == eos2 || token == eot;
        }

        struct PrefillCancelled
        {
        };

        class AudioEncoderFrontend : public models::minicpm_o::DuplexSession::AudioFrontend
        {
        public:
            AudioEncoderFrontend(const std::string &audio_gguf, const std::string &projector,
                                 int device)
                : encoder_(audio_gguf, projector, device)
            {
            }
            bool encode_unit(const int16_t *pcm16, int samples,
                             std::vector<float> &out) override
            {
                return encoder_.encode_unit(pcm16, samples, out);
            }
            void reset() override { encoder_.reset(); }

        private:
            models::minicpm_o::AudioEncoder encoder_;
        };
    } // namespace

    void GenerationHandle::push_event(GenerationEvent ev, bool close)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_)
                return;
            events_.push_back(std::move(ev));
            if (close)
                closed_ = true;
        }
        if (close)
            cv_.notify_all();
        else
            cv_.notify_one();
    }

    void GenerationHandle::start()
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Started;
        push_event(std::move(ev), false);
    }

    void GenerationHandle::set_phase(std::string phase, int prompt_tokens, int completion_tokens,
                                     int prefill_done_tokens)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Phase;
        ev.phase = std::move(phase);
        ev.prompt_tokens = prompt_tokens;
        ev.completion_tokens = completion_tokens;
        ev.prefill_done_tokens = prefill_done_tokens;
        push_event(std::move(ev), false);
    }

    void GenerationHandle::set_prefill_progress(int done_tokens, int total_tokens, bool baseline)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::PrefillProgress;
        ev.prefill_done_tokens = done_tokens;
        ev.prefill_total_tokens = total_tokens;
        ev.prefill_baseline = baseline;
        push_event(std::move(ev), false);
    }

    void GenerationHandle::push_reasoning(std::string delta)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Reasoning;
        ev.data = std::move(delta);
        push_event(std::move(ev), false);
    }

    void GenerationHandle::push_delta(std::string delta)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Delta;
        ev.data = std::move(delta);
        push_event(std::move(ev), false);
    }

    void GenerationHandle::finish(GenerationOutput output)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Done;
        ev.output = std::move(output);
        push_event(std::move(ev), true);
    }

    void GenerationHandle::fail(std::string message, int http_status)
    {
        GenerationEvent ev;
        ev.type = GenerationEvent::Type::Error;
        ev.data = std::move(message);
        ev.http_status = http_status;
        push_event(std::move(ev), true);
    }

    bool GenerationHandle::pop_event(GenerationEvent &out)
    {
        return try_pop_event(out, -1);
    }

    bool GenerationHandle::try_pop_event(GenerationEvent &out, int timeout_ms)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (events_.empty() && !closed_)
        {
            if (timeout_ms < 0)
                cv_.wait(lock, [this]() { return !events_.empty() || closed_; });
            else
                cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                             [this]() { return !events_.empty() || closed_; });
        }
        if (events_.empty())
            return false;
        out = std::move(events_.front());
        events_.pop_front();
        return true;
    }

    bool GenerationHandle::is_closed() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }

    void DuplexHandle::finish(DuplexUnitResult result)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (done_)
                return;
            result_ = std::move(result);
            done_ = true;
        }
        cv_.notify_all();
    }

    void DuplexHandle::fail(std::string message, int http_status)
    {
        DuplexUnitResult result;
        result.error = std::move(message);
        result.http_status = http_status;
        finish(std::move(result));
    }

    bool DuplexHandle::wait(DuplexUnitResult &out, int timeout_ms)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!done_)
        {
            if (timeout_ms < 0)
                cv_.wait(lock, [this]() { return done_; });
            else
                cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                             [this]() { return done_; });
        }
        if (!done_)
            return false;
        out = std::move(result_);
        return true;
    }

    namespace
    {
        std::unique_ptr<ServerModel> make_server_model(const ModelSpec &spec)
        {
            if (spec.gpus.empty() || spec.gpus.size() > 2)
                throw std::invalid_argument("model '" + spec.name +
                                            "': gpus must contain one or two device ids");
            if (spec.backend != "qwen4" && spec.backend != "glimmer" &&
                spec.backend != "minicpm_o" && spec.backend != "cascade3")
                throw std::invalid_argument("model '" + spec.name +
                                            "': backend must be 'qwen4', 'glimmer', "
                                            "'minicpm_o' or 'cascade3'");
            auto model = std::make_unique<ServerModel>();
            model->backend = spec.backend;
            if (spec.backend == "qwen4")
            {
                if (spec.ple.empty())
                    throw std::invalid_argument(
                        "model '" + spec.name +
                        "': Qwen4 requires a PLE shard path (--ple, models JSON 'ple', or "
                        "LAJILAO_QWEN4_PLE)");
                models::qwen4::Options options;
                options.model_path = spec.path;
                options.ple_path = spec.ple;
                options.num_gpus = static_cast<int>(spec.gpus.size());
                options.device0 = spec.gpus[0];
                if (spec.gpus.size() == 2)
                    options.device1 = spec.gpus[1];
                options.tensor_parallel = spec.gpus.size() == 2;
                options.split_layer = spec.split;
                options.context = spec.context;
                if (spec.spec > 0)
                    options.spec = spec.spec;
                options.lookup = spec.lookup;
                model->qwen4 = std::make_unique<models::qwen4::Model>(options);
                model->qwen4_tokenizer =
                    std::make_unique<Tokenizer>(Tokenizer::from_gguf_file(spec.path));
                return model;
            }

            if (spec.backend == "minicpm_o")
            {
                if (spec.audio.empty())
                    throw std::invalid_argument(
                        "model '" + spec.name +
                        "': MiniCPM-o duplex requires an audio encoder path ('audio')");
                models::minicpm_o::Options options;
                options.model_path = spec.path;
                options.num_gpus = static_cast<int>(spec.gpus.size());
                options.device0 = spec.gpus[0];
                if (spec.gpus.size() == 2)
                    options.device1 = spec.gpus[1];
                options.tensor_parallel = spec.gpus.size() == 2;
                options.split_layer = spec.split;
                options.context = spec.context;
                options.tts_path = spec.tts;
                options.tts_projector_path = spec.tts_projector;
                options.token2wav_dir = spec.token2wav;
                options.verbose = false;
                model->minicpm_o =
                    std::make_unique<models::minicpm_o::DuplexSession>(options);
                model->minicpm_o->set_audio_frontend(std::make_unique<AudioEncoderFrontend>(
                    spec.audio, spec.audio_projector, spec.gpus[0]));
                return model;
            }

            if (spec.backend == "cascade3")
            {
                models::cascade3::Options options;
                options.model_path = spec.path;
                options.num_gpus = static_cast<int>(spec.gpus.size());
                options.device0 = spec.gpus[0];
                if (spec.gpus.size() == 2)
                    options.device1 = spec.gpus[1];
                options.split_layer = spec.split;
                options.context = spec.context;
                options.verbose = false;
                model->cascade3 = std::make_unique<models::cascade3::Model>(options);
                model->cascade3_tokenizer =
                    std::make_unique<Tokenizer>(Tokenizer::from_gguf_file(spec.path));
                return model;
            }

            models::glimmer_1_5::GlimmerOptions options;
            options.model_path = spec.path;
            options.num_gpus = static_cast<int>(spec.gpus.size());
            options.device0 = spec.gpus[0];
            if (spec.gpus.size() == 2)
                options.device1 = spec.gpus[1];
            options.split_layer = spec.split;
            options.max_context = spec.context;
            model->glimmer = std::make_unique<models::glimmer_1_5::GlimmerModel>(options);
            if (!spec.dflash.empty())
                model->glimmer->enable_dflash(spec.dflash, -1, spec.path);
            return model;
        }
    } // namespace

    InferenceService::InferenceService(const ModelsConfig &config)
        : config_(config), cache_(config.models, make_server_model)
    {
        if (config_.models.empty())
            throw std::invalid_argument("InferenceService: models must not be empty");
        if (config_.find(config_.default_model) == nullptr)
            throw std::invalid_argument("InferenceService: unknown default model '" +
                                        config_.default_model + "'");

        // Resolve the default model's chat template before loading weights so
        // unsupported/mismatched templates fail fast at startup. Other models
        // are resolved lazily once on their first chat request and cached.
        (void)chat_template_codec(config_.default_model);

        // Load the default model at startup so configuration and VRAM errors
        // surface immediately. No worker/HTTP threads exist yet.
        cache_.ensure_loaded(config_.default_model);
        loaded_model_ = cache_.loaded_name();
        queue_.start();
    }

    InferenceService::~InferenceService()
    {
        cancel_all();
        queue_.stop();
    }

    bool InferenceService::has_model(const std::string &model_name) const
    {
        return config_.find(model_name) != nullptr;
    }

    ChatTemplateCodec InferenceService::chat_template_codec(const std::string &model_name) const
    {
        const ModelSpec *spec = config_.find(model_name);
        if (spec == nullptr)
            throw std::invalid_argument("unknown model '" + model_name + "'");
        // MiniCPM-o is consumed through the full-duplex endpoint and uses its
        // own slot protocol, not the text chat-template codecs.
        if (spec->backend == "minicpm_o")
            return ChatTemplateCodec::Qwen4;
        std::lock_guard<std::mutex> lock(chat_template_mu_);
        const auto cached = chat_template_cache_.find(model_name);
        if (cached != chat_template_cache_.end())
            return cached->second;
        const ResolvedChatTemplate resolved =
            resolve_chat_template(spec->path, spec->chat_template_codec, spec->name);
        require_chat_template_for_backend(resolved.codec, spec->backend, spec->name);
        chat_template_cache_.emplace(model_name, resolved.codec);
        return resolved.codec;
    }

    ServiceStatus InferenceService::status() const
    {
        ServiceStatus snapshot;
        {
            std::lock_guard<std::mutex> lock(status_mu_);
            snapshot.loaded_model = loaded_model_;
        }
        snapshot.default_model = config_.default_model;
        snapshot.queued = queue_.pending();
        return snapshot;
    }

    std::shared_ptr<GenerationHandle> InferenceService::submit(const std::string &model_name,
                                                               std::string prompt_text,
                                                               bool chat,
                                                               GenerationParams params)
    {
        if (!has_model(model_name))
        {
            std::string available;
            for (const auto &model : config_.models)
            {
                if (!available.empty())
                    available += ", ";
                available += model.name;
            }
            throw std::invalid_argument("unknown model '" + model_name +
                                        "' (available: " + available + ")");
        }
        if (config_.find(model_name)->backend == "minicpm_o")
            throw std::invalid_argument("model '" + model_name +
                                        "' is served through /v1/duplex (full-duplex API), "
                                        "not /v1/chat/completions");
        if (prompt_text.empty())
            throw std::invalid_argument("prompt is empty");
        if (params.max_tokens <= 0)
            throw std::invalid_argument("max_tokens must be positive");

        auto handle = std::make_shared<GenerationHandle>();
        {
            std::lock_guard<std::mutex> lock(handles_mu_);
            if (stopping_)
            {
                handle->fail("inference service is stopping", 503);
                return handle;
            }
            // Prune expired weak_ptrs so long-running servers do not accumulate
            // one entry per completed request.
            active_handles_.erase(
                std::remove_if(active_handles_.begin(), active_handles_.end(),
                               [](const std::weak_ptr<GenerationHandle> &weak)
                               { return weak.expired(); }),
                active_handles_.end());
            if (active_handles_.size() >= kMaxOutstandingRequests)
                throw QueueFullError("request queue full (max " +
                                     std::to_string(kMaxOutstandingRequests) +
                                     " outstanding requests)");
            active_handles_.push_back(handle);
        }
        const bool queued = queue_.submit(
            [this, handle, model_name, prompt_text = std::move(prompt_text), chat,
             params = std::move(params)]() mutable
            {
                run_job(std::move(handle), std::move(model_name), std::move(prompt_text), chat,
                        std::move(params));
            },
            [handle](std::exception_ptr ep)
            {
                try
                {
                    if (ep)
                        std::rethrow_exception(ep);
                }
                catch (const std::exception &e)
                {
                    handle->fail(e.what());
                }
                catch (...)
                {
                    handle->fail("unknown inference error");
                }
            },
            [handle]() { return handle->cancelled(); });
        if (!queued)
            handle->fail("inference service is stopping", 503);
        return handle;
    }

    std::string InferenceService::open_duplex_session(const std::string &model_name)
    {
        const ModelSpec *spec = config_.find(model_name);
        if (spec == nullptr)
            throw std::invalid_argument("unknown model '" + model_name + "'");
        if (spec->backend != "minicpm_o")
            throw std::invalid_argument("model '" + model_name +
                                        "' does not support full-duplex audio (backend is '" +
                                        spec->backend + "')");
        if (spec->audio.empty())
            throw std::invalid_argument("model '" + model_name +
                                        "': full-duplex requires an audio encoder path");
        auto state = std::make_shared<DuplexSessionState>();
        {
            std::lock_guard<std::mutex> lock(duplex_mu_);
            if (duplex_session_)
                duplex_session_->active.store(false);
            state->id = "duplex-" + std::to_string(duplex_next_id_++);
            state->model_name = model_name;
            duplex_session_ = state;
        }
        return state->id;
    }

    void InferenceService::close_duplex_session(const std::string &session_id)
    {
        std::lock_guard<std::mutex> lock(duplex_mu_);
        if (duplex_session_ && duplex_session_->id == session_id)
        {
            duplex_session_->active.store(false);
            duplex_session_.reset();
        }
    }

    std::shared_ptr<DuplexHandle> InferenceService::submit_duplex_unit(
        const std::string &session_id, std::vector<int16_t> pcm, float speak_threshold,
        int max_speak_tokens)
    {
        std::shared_ptr<DuplexSessionState> session;
        {
            std::lock_guard<std::mutex> lock(duplex_mu_);
            if (!duplex_session_ || duplex_session_->id != session_id ||
                !duplex_session_->active.load())
                throw std::invalid_argument("unknown or closed duplex session");
            session = duplex_session_;
        }
        if (pcm.empty() || pcm.size() > 16000)
            throw std::invalid_argument("duplex unit must contain 1..16000 PCM16 samples");
        if (speak_threshold < 0.0f || speak_threshold > 1.0f)
            throw std::invalid_argument("speak_threshold must be in [0, 1]");
        if (max_speak_tokens < 1 || max_speak_tokens > 26)
            throw std::invalid_argument("max_speak_tokens must be in [1, 26]");

        auto handle = std::make_shared<DuplexHandle>();
        {
            std::lock_guard<std::mutex> lock(duplex_handles_mu_);
            if (stopping_.load())
            {
                handle->fail("inference service is stopping", 503);
                return handle;
            }
            active_duplex_handles_.erase(
                std::remove_if(active_duplex_handles_.begin(), active_duplex_handles_.end(),
                               [](const std::weak_ptr<DuplexHandle> &weak)
                               { return weak.expired(); }),
                active_duplex_handles_.end());
            if (active_duplex_handles_.size() >= kMaxOutstandingRequests)
                throw QueueFullError("request queue full (max " +
                                     std::to_string(kMaxOutstandingRequests) +
                                     " outstanding requests)");
            active_duplex_handles_.push_back(handle);
        }
        const bool queued = queue_.submit(
            [this, handle, session, pcm = std::move(pcm), speak_threshold,
             max_speak_tokens]() mutable
            {
                run_duplex_job(handle, session, std::move(pcm), speak_threshold,
                               max_speak_tokens);
            },
            [handle](std::exception_ptr ep)
            {
                try
                {
                    if (ep)
                        std::rethrow_exception(ep);
                }
                catch (const std::exception &e)
                {
                    handle->fail(e.what());
                }
                catch (...)
                {
                    handle->fail("unknown duplex inference error");
                }
            },
            [handle]() { return handle->cancelled(); });
        if (!queued)
            handle->fail("inference service is stopping", 503);
        return handle;
    }

    void InferenceService::run_duplex_job(std::shared_ptr<DuplexHandle> handle,
                                          std::shared_ptr<DuplexSessionState> session,
                                          std::vector<int16_t> pcm, float speak_threshold,
                                          int max_speak_tokens)
    {
        try
        {
            if (handle->cancelled() || !session->active.load())
            {
                handle->fail("duplex request cancelled", 499);
                return;
            }
            const std::string &model_name = session->model_name;
            try
            {
                if (cache_.loaded_name() != model_name)
                {
                    std::lock_guard<std::mutex> lock(status_mu_);
                    loaded_model_.clear();
                }
                cache_.ensure_loaded(model_name);
                std::lock_guard<std::mutex> lock(status_mu_);
                loaded_model_ = cache_.loaded_name();
            }
            catch (const std::exception &e)
            {
                {
                    std::lock_guard<std::mutex> lock(status_mu_);
                    loaded_model_.clear();
                }
                handle->fail("failed to load model '" + model_name + "': " + e.what(), 503);
                return;
            }
            if (handle->cancelled() || !session->active.load())
            {
                handle->fail("duplex request cancelled", 499);
                return;
            }
            auto *model = cache_.get();
            if (model == nullptr || !model->minicpm_o)
            {
                handle->fail("loaded model is not a MiniCPM-o duplex backend", 500);
                return;
            }
            if (model->duplex_session_id != session->id)
            {
                model->minicpm_o->reset();
                model->duplex_session_id = session->id;
            }
            DuplexUnitResult result;
            result.output = model->minicpm_o->process_pcm16(
                pcm.data(), static_cast<int>(pcm.size()), speak_threshold, max_speak_tokens);
            result.ok = true;
            handle->finish(std::move(result));
        }
        catch (const std::exception &e)
        {
            handle->fail(e.what());
        }
        catch (...)
        {
            handle->fail("unknown duplex inference error");
        }
    }

    void InferenceService::cancel(const std::shared_ptr<GenerationHandle> &handle)
    {
        if (handle)
            handle->cancel();
        queue_.remove_cancelled();
    }

    void InferenceService::cancel_all()
    {
        std::lock_guard<std::mutex> lock(handles_mu_);
        // Stop accepting new submissions under the same lock so a request that
        // parses during shutdown cannot slip a live handle past cancel_all().
        stopping_.store(true, std::memory_order_release);
        for (auto &weak : active_handles_)
        {
            if (auto h = weak.lock())
                h->cancel();
        }
        active_handles_.clear();
        {
            std::lock_guard<std::mutex> duplex_lock(duplex_mu_);
            if (duplex_session_)
                duplex_session_->active.store(false);
            duplex_session_.reset();
        }
        {
            std::lock_guard<std::mutex> lock(duplex_handles_mu_);
            for (auto &weak : active_duplex_handles_)
            {
                if (auto h = weak.lock())
                    h->cancel();
            }
            active_duplex_handles_.clear();
        }
        queue_.remove_cancelled();
    }

    void InferenceService::stop() { queue_.stop(); }

    void InferenceService::run_job(std::shared_ptr<GenerationHandle> handle,
                                   std::string model_name, std::string prompt_text, bool chat,
                                   GenerationParams params)
    {
        try
        {
            // Shutdown marks queued requests cancelled. Skip them before touching
            // the cache: a cancelled cross-model job should not unload/reload a
            // 30B model just because the queue drained during shutdown.
            if (handle->cancelled())
            {
                handle->finish(GenerationOutput{"", "cancelled", 0, 0});
                return;
            }

            handle->start();
            try
            {
                if (cache_.loaded_name() != model_name)
                {
                    // The old model is about to be unloaded; do not report it as loaded
                    // while the new model is still loading.
                    std::lock_guard<std::mutex> lock(status_mu_);
                    loaded_model_.clear();
                }
                cache_.ensure_loaded(model_name);
                std::lock_guard<std::mutex> lock(status_mu_);
                loaded_model_ = cache_.loaded_name();
            }
            catch (const std::exception &e)
            {
                {
                    std::lock_guard<std::mutex> lock(status_mu_);
                    loaded_model_.clear();
                }
                handle->fail("failed to load model '" + model_name + "': " + e.what(), 503);
                return;
            }

            auto *model = cache_.get();
            const bool is_qwen4 = model->backend == "qwen4";
            const bool is_cascade3 = model->backend == "cascade3";
            const Tokenizer &tok = is_qwen4
                                       ? *model->qwen4_tokenizer
                                       : (is_cascade3 ? *model->cascade3_tokenizer
                                                      : model->glimmer->tokenizer());
            const int max_context = cache_.spec(model_name).context;
            std::vector<int32_t> prompt;
            try
            {
                prompt = tok.encode(prompt_text, true);
            }
            catch (const std::exception &e)
            {
                handle->fail(std::string("tokenization failed: ") + e.what(), 400);
                return;
            }
            if (prompt.empty())
            {
                handle->fail("prompt produced no tokens", 400);
                return;
            }
            if (prompt.size() >= static_cast<size_t>(max_context))
            {
                handle->fail("prompt exceeds context length (" +
                                 std::to_string(max_context) + " tokens)",
                             400);
                return;
            }
            const int prompt_tokens = static_cast<int>(prompt.size());
            const int remaining = max_context - prompt_tokens;
            if (params.max_tokens > remaining)
                params.max_tokens = remaining;
            if (params.max_tokens <= 0)
            {
                handle->fail("max_tokens must be positive", 400);
                return;
            }

            const int32_t eos1 = is_qwen4
                                     ? tok.eos_id()
                                     : (is_cascade3 ? tok.eos_id()
                                                    : model->glimmer->config().eos_id);
            const int32_t eos2 = is_qwen4
                                     ? tok.pad_id()
                                     : (is_cascade3 ? 2 : tok.eos_id());
            const int32_t eot = (is_qwen4 || is_cascade3) ? -1 : tok.eot_id();
            const bool greedy = params.temperature <= 0.0f;
            const float top_p = params.top_p > 0.0f ? params.top_p : 1.0f;
            const uint64_t seed =
                static_cast<uint64_t>(
                    std::chrono::high_resolution_clock::now().time_since_epoch().count()) ^
                reinterpret_cast<uintptr_t>(handle.get());
            std::mt19937_64 rng(seed);

            std::string raw;
            std::string plain;
            std::string reasoning;
            std::string content_text;
            std::vector<ToolCall> tool_calls;
            std::string emitted;
            size_t emitted_reasoning = 0;
            int completion_tokens = 0;
            int cached_tokens = 0;
            std::string finish_reason = "length";

            auto emit_safe = [&](const std::string &visible, bool flush_all) -> bool
            {
                bool stopped = false;
                size_t safe_end = flush_all
                                      ? visible.size()
                                      : stream_emit_limit(visible, params.stop, &stopped);
                if (!flush_all)
                    safe_end = std::min(safe_end, utf8_safe_prefix_len(visible));
                if (safe_end < emitted.size())
                    emitted.clear();
                if (safe_end > emitted.size())
                {
                    const std::string chunk =
                        visible.substr(emitted.size(), safe_end - emitted.size());
                    handle->push_delta(utf8_sanitize(chunk));
                    emitted.assign(visible.data(), safe_end);
                }
                return stopped;
            };
            auto emit_reasoning = [&](const std::string &r, bool flush_all)
            {
                size_t safe_end = r.size();
                if (!flush_all)
                {
                    bool dummy = false;
                    safe_end = stream_emit_limit(r, {}, &dummy);
                    safe_end = std::min(safe_end, utf8_safe_prefix_len(r));
                }
                if (safe_end > emitted_reasoning)
                {
                    const std::string chunk =
                        r.substr(emitted_reasoning, safe_end - emitted_reasoning);
                    handle->push_reasoning(utf8_sanitize(chunk));
                    emitted_reasoning = safe_end;
                }
            };

            auto parse_output = [&](const std::string &text) -> ChatOutput
            {
                if (is_qwen4 || is_cascade3)
                    return parse_qwen4_chat_output(text, params.tools,
                                                   params.include_reasoning);
                return parse_chat_output(text, params.tools);
            };

            auto process_token = [&](int32_t token) -> bool
            {
                if (is_stop_token(token, eos1, eos2, eot))
                {
                    finish_reason = "stop";
                    return false;
                }

                const std::vector<int32_t> one{token};
                raw += tok.decode(one, false);
                plain += tok.decode(one, true);
                ++completion_tokens;
                if (completion_tokens == 1 || (completion_tokens & 31) == 0)
                    handle->set_phase("decode", prompt_tokens, completion_tokens);

                if (chat)
                {
                    ChatOutput parsed = parse_output(raw);
                    reasoning = params.include_reasoning ? std::move(parsed.reasoning)
                                                         : std::string();
                    content_text = std::move(parsed.content);
                    tool_calls = std::move(parsed.tool_calls);
                    if (params.include_reasoning)
                        emit_reasoning(reasoning, false);
                    bool stopped = false;
                    size_t limit = stream_emit_limit(content_text, params.stop, &stopped);
                    limit = std::min(limit, utf8_safe_prefix_len(content_text));
                    if (limit > emitted.size())
                    {
                        handle->push_delta(utf8_sanitize(
                            content_text.substr(emitted.size(), limit - emitted.size())));
                        emitted.assign(content_text.data(), limit);
                    }
                    if (stopped)
                    {
                        finish_reason = "stop";
                        return false;
                    }
                    return true;
                }

                std::string visible = plain;
                bool stopped = false;
                const size_t limit = stream_emit_limit(visible, params.stop, &stopped);
                if (stopped)
                {
                    emit_safe(visible.substr(0, limit), true);
                    finish_reason = "stop";
                    return false;
                }
                emit_safe(visible, false);
                (void)content_text;
                return true;
            };

            if (is_qwen4)
            {
                // Dependency: ServerModel.qwen4 (+ tokenizer) -> prefill -> forwarded token
                // loop. Greedy uses last_argmax(); sampling reuses copy_last_logits().
                if (handle->cancelled())
                {
                    finish_reason = "cancelled";
                }
                else
                {
                    auto &qwen4 = *model->qwen4;
                    const int reused = qwen4.prepare_prefix(prompt);
                    cached_tokens = reused;
                    handle->set_phase("prefill", prompt_tokens, completion_tokens, reused);
                    bool prefill_cancelled = false;
                    if (reused < static_cast<int>(prompt.size()))
                    {
                        std::vector<int32_t> suffix(prompt.begin() + reused, prompt.end());
                        const auto on_progress = [handle, reused, prompt_tokens](int done,
                                                                                 int) {
                            if (handle->cancelled())
                                throw PrefillCancelled{};
                            handle->set_prefill_progress(reused + done, prompt_tokens);
                        };
                        try
                        {
                            qwen4.prefill(suffix, true, on_progress);
                        }
                        catch (const PrefillCancelled &)
                        {
                            finish_reason = "cancelled";
                            prefill_cancelled = true;
                        }
                    }
                    else
                    {
                        handle->set_prefill_progress(prompt_tokens, prompt_tokens);
                    }
                    if (!prefill_cancelled)
                    {
                        auto next_token = [&]() -> int32_t
                        {
                            if (greedy)
                                return qwen4.last_argmax();
                            return qwen4.sample_last(params.temperature, top_p, rng(), params.top_k);
                        };
                        if (greedy && qwen4.can_spec_decode())
                        {
                            auto on_token = [&](int32_t token) -> bool
                            {
                                if (handle->cancelled())
                                {
                                    finish_reason = "cancelled";
                                    return false;
                                }
                                if (!process_token(token))
                                    return false;
                                return completion_tokens < params.max_tokens;
                            };
                            qwen4.decode_spec_stream(params.max_tokens + 1, on_token);
                        }
                        else
                        {
                            int32_t token = next_token();
                            for (int generated = 0; generated < params.max_tokens; ++generated)
                            {
                                if (handle->cancelled())
                                {
                                    finish_reason = "cancelled";
                                    break;
                                }
                                if (!process_token(token))
                                    break;
                                if (generated + 1 >= params.max_tokens)
                                    break;
                                if (greedy)
                                    qwen4.forward_token(token, true);
                                else
                                    qwen4.forward_token(token, true, false);
                                token = next_token();
                            }
                        }
                    }
                    if (finish_reason == "cancelled" || handle->cancelled())
                    {
                        if (finish_reason != "stop")
                            finish_reason = "cancelled";
                        qwen4.reset();
                    }
                }
            }
            else if (is_cascade3)
            {
                auto &c3 = *model->cascade3;
                if (handle->cancelled())
                {
                    finish_reason = "cancelled";
                }
                else
                {
                    const int reused = c3.prepare_prefix(prompt);
                    cached_tokens = reused;
                    handle->set_phase("prefill", prompt_tokens, completion_tokens, reused);
                    bool prefill_cancelled = false;
                    if (reused < static_cast<int>(prompt.size()))
                    {
                        std::vector<int32_t> suffix(prompt.begin() + reused, prompt.end());
                        const auto on_progress = [handle, reused, prompt_tokens](int done,
                                                                                 int) {
                            if (handle->cancelled())
                                throw PrefillCancelled{};
                            handle->set_prefill_progress(reused + done, prompt_tokens);
                        };
                        try
                        {
                            c3.prefill(suffix, true, on_progress);
                        }
                        catch (const PrefillCancelled &)
                        {
                            finish_reason = "cancelled";
                            prefill_cancelled = true;
                        }
                    }
                    else
                    {
                        handle->set_prefill_progress(prompt_tokens, prompt_tokens);
                    }
                    if (!prefill_cancelled)
                    {
                        auto next_token = [&]() -> int32_t
                        {
                            if (greedy)
                                return c3.last_argmax();
                            return c3.sample_last(params.temperature, top_p, rng(),
                                                  params.top_k);
                        };
                        int32_t token = next_token();
                        for (int generated = 0; generated < params.max_tokens; ++generated)
                        {
                            if (handle->cancelled())
                            {
                                finish_reason = "cancelled";
                                break;
                            }
                            if (!process_token(token))
                                break;
                            if (generated + 1 >= params.max_tokens)
                                break;
                            c3.forward_token(token, true);
                            token = next_token();
                        }
                    }
                    if (finish_reason == "cancelled" || handle->cancelled())
                    {
                        if (finish_reason != "stop")
                            finish_reason = "cancelled";
                        c3.reset();
                    }
                }
            }
            else if (greedy && model->glimmer->dflash_enabled())
            {
                // DFlash2 performs batched/pipelined prefill plus speculative verification
                // internally and invokes the callback as target tokens are committed.
                if (handle->cancelled())
                {
                    finish_reason = "cancelled";
                }
                else
                {
                    auto on_token = [&](int32_t token) -> bool
                    {
                        if (handle->cancelled())
                        {
                            finish_reason = "cancelled";
                            return false;
                        }
                        return process_token(token);
                    };
                    models::glimmer_1_5::DFlash2Stats dflash_stats;
                    handle->set_phase("prefill", prompt_tokens, completion_tokens);
                    const int prefix_hint = model->glimmer->reusable_prefix_length(prompt);
                    bool first_prefill_progress = true;
                    auto on_prefill = [&](int done, int total)
                    {
                        if (first_prefill_progress)
                        {
                            first_prefill_progress = false;
                            handle->set_prefill_progress(done, total, true);
                        }
                        else
                            handle->set_prefill_progress(done, total);
                    };
                    (void)model->glimmer->generate_greedy_dflash2(prompt, params.max_tokens,
                                                         &dflash_stats, nullptr, on_token,
                                                         prefix_hint, on_prefill);
                    cached_tokens = dflash_stats.prefix_reused;
                    if (const char *log = std::getenv("LAJILAO_LOG_DFLASH_STATS");
                        log && log[0] != '\0' && log[0] != '0')
                    {
                        const double accept = dflash_stats.drafted > 0
                                                  ? 100.0 * dflash_stats.accepted /
                                                        dflash_stats.drafted
                                                  : 0.0;
                        std::cerr << "dflash request: prompt_tokens=" << prompt_tokens
                                  << " completion_tokens=" << completion_tokens
                                  << " blocks=" << dflash_stats.blocks
                                  << " drafted=" << dflash_stats.drafted
                                  << " accepted=" << dflash_stats.accepted
                                  << " accept_rate=" << accept << "%"
                                  << " prefix_reused=" << dflash_stats.prefix_reused
                                  << " prefill_s=" << dflash_stats.prefill_s
                                  << " decode_s=" << dflash_stats.decode_s << '\n'
                                  << std::flush;
                    }
                    // The model also stops internally on its configured EOS token.
                    if (finish_reason == "length" && completion_tokens < params.max_tokens)
                        finish_reason = "stop";
                }
            }
            else
            {
                if (handle->cancelled())
                {
                    finish_reason = "cancelled";
                }
                else
                {
                    const int prefix = model->glimmer->reusable_prefix_length(prompt);
                    model->glimmer->set_position(prefix);
                    cached_tokens = prefix;
                    handle->set_phase("prefill", prompt_tokens, completion_tokens, prefix);
                    const auto on_progress = [handle, prefix, prompt_tokens](int done, int)
                    {
                        handle->set_prefill_progress(prefix + done, prompt_tokens);
                    };
                    std::vector<float> logits;
                    int32_t token = 0;
                    if (greedy)
                    {
                        token = model->glimmer->prefill_batch(
                            prompt.data() + prefix,
                            static_cast<int>(prompt.size()) - prefix, nullptr, on_progress);
                    }
                    else
                    {
                        (void)model->glimmer->prefill_batch(
                            prompt.data() + prefix,
                            static_cast<int>(prompt.size()) - prefix, &logits, on_progress);
                        token = sample_token(logits, params.temperature, top_p, rng,
                                             params.top_k);
                    }
                    for (int generated = 0; generated < params.max_tokens; ++generated)
                    {
                        if (handle->cancelled())
                        {
                            finish_reason = "cancelled";
                            break;
                        }
                        if (generated > 0)
                            token = greedy
                                        ? model->glimmer->forward_token(token, nullptr)
                                        : model->glimmer->forward_token_sampled(
                                              token, params.temperature, top_p, params.top_k,
                                              rng());
                        if (!process_token(token))
                            break;
                    }
                }
            }

            if (finish_reason == "cancelled" && !is_qwen4 && !is_cascade3)
                model->glimmer->reset_sequence();

            // Flush any remaining visible text (held-back stop prefixes / UTF-8 tail).
            if (chat)
            {
                ChatOutput parsed = parse_output(raw);
                reasoning = params.include_reasoning ? std::move(parsed.reasoning)
                                                     : std::string();
                content_text = std::move(parsed.content);
                tool_calls = std::move(parsed.tool_calls);
                if (!params.include_reasoning)
                    reasoning.clear();
                emit_reasoning(reasoning, true);
            }
            const std::string final_visible = chat ? content_text : plain;
            std::string final_text;
            if (finish_reason == "stop")
            {
                bool stopped = false;
                final_text = apply_stop_sequence(final_visible, params.stop, &stopped);
                emit_safe(final_text, true);
            }
            else
            {
                final_text = final_visible;
                emit_safe(final_text, true);
            }
            final_text = utf8_sanitize(final_text);
            reasoning = utf8_sanitize(reasoning);
            for (auto &tc : tool_calls)
                tc.arguments = utf8_sanitize(tc.arguments);

            GenerationOutput output{final_text, finish_reason, completion_tokens, prompt_tokens};
            output.reasoning = reasoning;
            output.tool_calls = std::move(tool_calls);
            output.cached_tokens = cached_tokens;
            // OpenAI clients expect finish_reason="tool_calls" when the model
            // emitted at least one complete tool call.
            if (!output.tool_calls.empty() && output.finish_reason != "cancelled")
                output.finish_reason = "tool_calls";
            handle->finish(std::move(output));
        }
        catch (const std::exception &e)
        {
            handle->fail(e.what());
        }
        catch (...)
        {
            handle->fail("unknown inference error");
        }
    }

} // namespace lajilao::server
