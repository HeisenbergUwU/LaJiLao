#include "lajilao/server/model_cache.hpp"
#include "lajilao/server/monitor.hpp"

#include "lajilao/server/gpu_control.hpp"
#include "lajilao/server/job_queue.hpp"
#include "lajilao/server/model_config.hpp"
#include "lajilao/server/openai.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

    void test_render_chat()
    {
        const std::vector<lajilao::server::ChatMessage> msgs = {
            {"system", "You are helpful."},
            {"user", "Hello <|eot|> world"},
        };
        const std::string prompt = lajilao::server::render_chat_prompt(msgs);
        CHECK(prompt.find("<|start|>system<|message|>You are helpful.<|eot|>") != std::string::npos);
        CHECK(prompt.find("<|start|>user<|message|>Hello < |eot|> world<|eot|>") != std::string::npos);
        CHECK(prompt.size() >= std::string("<|start|>assistant").size());
        CHECK(prompt.substr(prompt.size() - std::string("<|start|>assistant").size()) ==
              "<|start|>assistant");
    }

    void test_stop_sequence()
    {
        bool stopped = false;
        CHECK(lajilao::server::apply_stop_sequence("hello world!", {"world"}, &stopped) == "hello ");
        CHECK(stopped);
        stopped = false;
        CHECK(lajilao::server::apply_stop_sequence("hello world!", {"xyz", "!", ""}, &stopped) ==
              "hello world");
        CHECK(stopped);
        stopped = false;
        CHECK(lajilao::server::apply_stop_sequence("hello", {}, &stopped) == "hello");
        CHECK(!stopped);
        stopped = true;
        CHECK(lajilao::server::apply_stop_sequence("hello", {"zzz"}, &stopped) == "hello");
        CHECK(!stopped);
    }

    void test_stream_emit_limit()
    {
        bool stopped = false;
        // Partial stop sequence suffix is held back.
        CHECK(lajilao::server::stream_emit_limit("hello EN", {"END"}, &stopped) == 6);
        CHECK(!stopped);
        CHECK(lajilao::server::stream_emit_limit("hello END", {"END"}, &stopped) == 6);
        CHECK(stopped);
        // Incomplete UTF-8 sequence is held back until the next token completes it.
        const std::string chi = "中"; // 3 bytes
        const std::string partial = std::string("a") + chi.substr(0, 2);
        CHECK(lajilao::server::stream_emit_limit(partial, {}, &stopped) == 1);
        CHECK(!stopped);
        CHECK(lajilao::server::stream_emit_limit(std::string("a") + chi, {}, &stopped) ==
              4);
        // Complete text with no stop passes through.
        CHECK(lajilao::server::stream_emit_limit("hello world", {}, &stopped) == 11);
        CHECK(!stopped);
    }

    void test_sampling()
    {
        std::mt19937_64 rng(42);
        std::vector<float> logits = {1.0f, 5.0f, 3.0f};
        CHECK(lajilao::server::sample_token(logits, 0.0f, 1.0f, rng) == 1);
        // Top-p tiny keeps only the argmax.
        CHECK(lajilao::server::sample_token(logits, 1.0f, 0.01f, rng) == 1);
        // Temperature sampling stays in range and respects top_p mask.
        for (int i = 0; i < 50; ++i)
        {
            const int32_t id = lajilao::server::sample_token(logits, 1.0f, 0.86f, rng);
            CHECK(id == 1);
        }
    }

    void test_job_queue()
    {
        lajilao::server::SerialJobQueue queue;
        queue.start();
        std::vector<int> order;
        std::mutex order_mu;
        std::atomic<int> done{0};
        for (int i = 0; i < 4; ++i)
        {
            const bool ok = queue.submit([&, i]()
            {
                std::lock_guard<std::mutex> lock(order_mu);
                order.push_back(i);
                ++done;
            });
            CHECK(ok);
        }
        // A throwing job must not stop the worker.
        std::atomic<bool> error_seen{false};
        CHECK(queue.submit([]() { throw std::runtime_error("boom"); },
                           [&](std::exception_ptr)
                           {
                               try
                               {
                                   std::rethrow_exception(std::current_exception());
                               }
                               catch (const std::runtime_error &)
                               {
                                   error_seen.store(true);
                               }
                           }));
        CHECK(queue.submit([&]() { ++done; }));
        for (int i = 0; i < 200 && (done.load() < 5 || !error_seen.load()); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(done.load() == 5);
        CHECK(error_seen.load());
        {
            std::lock_guard<std::mutex> lock(order_mu);
            CHECK((order == std::vector<int>{0, 1, 2, 3}));
        }
        queue.stop();
        CHECK(!queue.submit([&]() { ++done; }));
        CHECK(done.load() == 5);
    }

    template <typename Fn>
    bool throws_invalid_argument(Fn &&fn)
    {
        try
        {
            fn();
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        catch (...)
        {
            return false;
        }
        return false;
    }

    void test_parse_models_config()
    {
        using nlohmann::ordered_json;
        using lajilao::server::parse_models_config;

        const ordered_json root = ordered_json::parse(R"({
            "default_model": "main",
            "models": {
                "main": {
                    "path": "/models/main.gguf",
                    "gpus": [1, 0],
                    "split": 12,
                    "context": 8192,
                    "dflash": "/models/main-dflash.gguf"
                },
                "small": {
                    "path": "/models/small.gguf",
                    "context": 2048
                }
            }
        })");
        const auto cfg = parse_models_config(root, {0, 1}, -1, 4096);
        CHECK(cfg.models.size() == 2);
        CHECK(cfg.default_model == "main");
        const auto *main = cfg.find("main");
        CHECK(main != nullptr);
        if (main)
        {
            CHECK(main->path == "/models/main.gguf");
            CHECK((main->gpus == std::vector<int>{1, 0}));
            CHECK(main->split == 12);
            CHECK(main->context == 8192);
            CHECK(main->dflash == "/models/main-dflash.gguf");
            CHECK(main->backend == "qwen4");
            CHECK(main->ple.empty());
            CHECK(main->chat_template_codec == "auto");
            CHECK(std::fabs(main->sampling.temperature - 1.0f) < 1e-6f);
            CHECK(std::fabs(main->sampling.top_p - 0.95f) < 1e-6f);
            CHECK(main->sampling.top_k == 20);
        }
        const auto *small = cfg.find("small");
        CHECK(small != nullptr);
        if (small)
        {
            CHECK((small->gpus == std::vector<int>{0, 1}));
            CHECK(small->split == -1);
            CHECK(small->context == 2048);
            CHECK(small->dflash.empty());
            CHECK(small->backend == "qwen4");
            CHECK(small->ple.empty());
            CHECK(small->chat_template_codec == "auto");
        }
        const auto cfg_backend = parse_models_config(
            ordered_json::parse(R"({"models":{
                "q":{"path":"/q.gguf","ple":"/q-ple.gguf","backend":"qwen4"},
                "g":{"path":"/g.gguf","backend":"glimmer","ple":null}}})"),
            {0, 1}, -1, 4096);
        CHECK(cfg_backend.find("q")->backend == "qwen4");
        CHECK(cfg_backend.find("q")->ple == "/q-ple.gguf");
        CHECK(cfg_backend.find("g")->backend == "glimmer");
        CHECK(cfg_backend.find("g")->ple.empty());
        CHECK(std::fabs(cfg_backend.find("g")->sampling.temperature - 1.0f) < 1e-6f);
        CHECK(std::fabs(cfg_backend.find("g")->sampling.top_p - 0.95f) < 1e-6f);
        CHECK(cfg_backend.find("g")->sampling.top_k == 64);

        // Official Cascade-3 defaults disable top-k; models JSON can override.
        const auto cfg_sampling = parse_models_config(
            ordered_json::parse(R"({"models":{
                "c":{"path":"/c.gguf","backend":"cascade3"},
                "o":{"path":"/o.gguf","backend":"minicpm_o"},
                "t":{"path":"/t.gguf","backend":"cascade3","temperature":0.7,"top_p":0.8,"top_k":32}}})"),
            {0, 1}, -1, 4096);
        CHECK(std::fabs(cfg_sampling.find("c")->sampling.temperature - 1.0f) < 1e-6f);
        CHECK(std::fabs(cfg_sampling.find("c")->sampling.top_p - 0.95f) < 1e-6f);
        CHECK(cfg_sampling.find("c")->sampling.top_k == 0);
        CHECK(std::fabs(cfg_sampling.find("o")->sampling.temperature - 0.6f) < 1e-6f);
        CHECK(std::fabs(cfg_sampling.find("o")->sampling.top_p - 0.95f) < 1e-6f);
        CHECK(cfg_sampling.find("o")->sampling.top_k == 20);
        CHECK(std::fabs(cfg_sampling.find("t")->sampling.temperature - 0.7f) < 1e-6f);
        CHECK(std::fabs(cfg_sampling.find("t")->sampling.top_p - 0.8f) < 1e-6f);
        CHECK(cfg_sampling.find("t")->sampling.top_k == 32);

        const auto cfg_minicpm = parse_models_config(
            ordered_json::parse(R"({"models":{"omni":{"path":"/omni.gguf","backend":"minicpm_o",
                "audio":"/audio.gguf","audio_projector":"/audio-proj.gguf",
                "tts":"/tts.gguf","tts_projector":"/tts-proj.gguf",
                "token2wav":"/t2w"}}})"),
            {0, 1}, -1, 4096);
        CHECK(cfg_minicpm.find("omni")->backend == "minicpm_o");
        CHECK(cfg_minicpm.find("omni")->audio == "/audio.gguf");
        CHECK(cfg_minicpm.find("omni")->audio_projector == "/audio-proj.gguf");
        CHECK(cfg_minicpm.find("omni")->tts == "/tts.gguf");
        CHECK(cfg_minicpm.find("omni")->tts_projector == "/tts-proj.gguf");
        CHECK(cfg_minicpm.find("omni")->token2wav == "/t2w");
        CHECK(cfg.find("missing") == nullptr);

        // Chat-template codec setting is validated and inherited like backend.
        const auto cfg_codec = parse_models_config(
            ordered_json::parse(R"({"models":{
                "a":{"path":"/a.gguf","chat_template_codec":"qwen4"},
                "b":{"path":"/b.gguf","chat_template_codec":"auto"},
                "c":{"path":"/c.gguf"}}})"),
            {0, 1}, -1, 4096, {}, {}, "glimmer", {}, "glimmer");
        CHECK(cfg_codec.find("a")->chat_template_codec == "qwen4");
        CHECK(cfg_codec.find("b")->chat_template_codec == "auto");
        CHECK(cfg_codec.find("c")->chat_template_codec == "glimmer");

        // Omitted dflash inherits the fallback; explicit null/empty disables it.
        const auto cfg_fallback = parse_models_config(
            ordered_json::parse(R"({"models":{"m":{"path":"/m.gguf"}}})"),
            {0, 1}, -1, 4096, {}, "/models/default-dflash.gguf");
        CHECK(cfg_fallback.find("m")->dflash == "/models/default-dflash.gguf");
        const auto cfg_disabled = parse_models_config(
            ordered_json::parse(
                R"({"models":{"m":{"path":"/m.gguf","dflash":null},"n":{"path":"/n.gguf","dflash":""}}})"),
            {0, 1}, -1, 4096, {}, "/models/default-dflash.gguf");
        CHECK(cfg_disabled.find("m")->dflash.empty());
        CHECK(cfg_disabled.find("n")->dflash.empty());

        // Omitting default_model uses the first key in insertion order.
        const ordered_json no_default = ordered_json::parse(R"({
            "models": {
                "zeta": {"path": "/z.gguf"},
                "alpha": {"path": "/a.gguf"}
            }
        })");
        const auto cfg2 = parse_models_config(no_default, {0, 1}, -1, 4096);
        CHECK(cfg2.default_model == "zeta");

        // CLI override wins over file default.
        const auto cfg3 = parse_models_config(root, {0, 1}, -1, 4096, "small");
        CHECK(cfg3.default_model == "small");

        auto bad = [&](const ordered_json &bad_root, const std::string &override_name = {})
        {
            CHECK(throws_invalid_argument(
                [&]() { (void)parse_models_config(bad_root, {0, 1}, -1, 4096, override_name); }));
        };
        bad(root, "nope");
        bad(ordered_json::object());
        bad(ordered_json{{"models", ordered_json::object()}});
        bad(ordered_json{{"models", ordered_json::array()}});
        bad(ordered_json{{"models", {{"m", "bad"}}}});
        bad(ordered_json{{"models", {{"m", ordered_json::object()}}}});
        bad(ordered_json{{"models", {{"m", {{"path", ""}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", ordered_json::array()}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", {0, 1, 2}}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", {"0"}}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"context", 0}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}}}}, {"default_model", 3}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}}}}, {"default_model", "x"}}});
        bad(ordered_json{{"models", ordered_json(nullptr)}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", {-1}}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", {true}}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"gpus", {0.5}}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"split", true}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"split", 1.5}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"context", true}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"context", -8}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"dflash", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"backend", "other"}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"backend", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"ple", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"audio", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"audio_projector", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"tts", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"tts_projector", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"token2wav", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"chat_template_codec", "other"}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"chat_template_codec", 1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"chat_template_codec", ""}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"temperature", -1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"temperature", "hot"}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"top_p", 0}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"top_p", 1.5}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"top_k", -1}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"top_k", 1.5}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}, {"top_k", 1025}}}}}});
        bad(ordered_json{{"models", {{"m", {{"path", "/m.gguf"}}}}, {"default_model", ""}}});
        CHECK(throws_invalid_argument(
            [&]() { (void)parse_models_config(ordered_json::parse(R"({"models":{"m":{"path":"/m.gguf"}}})"), {0, 1}, -1, 4096, {}, {}, "qwen4", {}, "other"); }));
    }

    void test_single_model_config()
    {
        const auto cfg = lajilao::server::single_model_config("/tmp/m.gguf", {0, 1}, -1, 4096);
        CHECK(cfg.models.size() == 1);
        CHECK(cfg.default_model == "/tmp/m.gguf");
        CHECK(cfg.models[0].name == "/tmp/m.gguf");
        CHECK(cfg.models[0].path == "/tmp/m.gguf");
        CHECK((cfg.models[0].gpus == std::vector<int>{0, 1}));
        CHECK(cfg.models[0].split == -1);
        CHECK(cfg.models[0].context == 4096);
        CHECK(cfg.models[0].dflash.empty());
        CHECK(cfg.models[0].backend == "qwen4");
        CHECK(cfg.models[0].ple.empty());
        CHECK(cfg.models[0].chat_template_codec == "auto");

        const auto cfg_dflash = lajilao::server::single_model_config(
            "/tmp/m.gguf", {0, 1}, -1, 4096, "/tmp/dflash.gguf");
        CHECK(cfg_dflash.models[0].dflash == "/tmp/dflash.gguf");

        const auto cfg_qwen4 = lajilao::server::single_model_config(
            "/tmp/m.gguf", {0, 1}, -1, 4096, {}, "/tmp/ple.gguf");
        CHECK(cfg_qwen4.models[0].ple == "/tmp/ple.gguf");
        CHECK(cfg_qwen4.models[0].backend == "qwen4");
        const auto cfg_glimmer = lajilao::server::single_model_config(
            "/tmp/m.gguf", {0, 1}, -1, 4096, {}, {}, "glimmer");
        CHECK(cfg_glimmer.models[0].backend == "glimmer");
        CHECK(cfg_glimmer.models[0].chat_template_codec == "auto");
        const auto cfg_codec = lajilao::server::single_model_config(
            "/tmp/m.gguf", {0, 1}, -1, 4096, {}, {}, "qwen4", "qwen4");
        CHECK(cfg_codec.models[0].chat_template_codec == "qwen4");
        const auto cfg_omni = lajilao::server::single_model_config(
            "/tmp/m.gguf", {0, 1}, -1, 4096, {}, {}, "minicpm_o", "auto",
            "/tmp/audio.gguf", "/tmp/aproj.gguf", "/tmp/tts.gguf", "/tmp/tproj.gguf",
            "/tmp/t2w");
        CHECK(cfg_omni.models[0].backend == "minicpm_o");
        CHECK(cfg_omni.models[0].audio == "/tmp/audio.gguf");
        CHECK(cfg_omni.models[0].audio_projector == "/tmp/aproj.gguf");
        CHECK(cfg_omni.models[0].tts == "/tmp/tts.gguf");
        CHECK(cfg_omni.models[0].tts_projector == "/tmp/tproj.gguf");
        CHECK(cfg_omni.models[0].token2wav == "/tmp/t2w");
        CHECK(std::fabs(cfg_omni.models[0].sampling.temperature - 0.6f) < 1e-6f);
        CHECK(std::fabs(cfg_omni.models[0].sampling.top_p - 0.95f) < 1e-6f);
        CHECK(cfg_omni.models[0].sampling.top_k == 20);
        CHECK(throws_invalid_argument([&]() {
            (void)lajilao::server::single_model_config(
                "/tmp/m.gguf", {0, 1}, -1, 4096, {}, {}, "qwen4", "bogus");
        }));
    }

    struct FakeModel
    {
        FakeModel(std::string model_name, std::vector<std::string> *log)
            : name(std::move(model_name)), events(log)
        {
            events->push_back("load:" + name);
        }
        ~FakeModel() { events->push_back("destroy:" + name); }
        std::string name;
        std::vector<std::string> *events;
    };

    void test_model_cache()
    {
        using lajilao::server::ModelCache;
        using lajilao::server::ModelSpec;
        const std::vector<ModelSpec> specs = {
            {"A", "/a.gguf", {0, 1}, -1, 4096, {}, {}, "qwen4", "auto", {}, {}, {}, {}, {}, {}, {}, {}},
            {"B", "/b.gguf", {0, 1}, -1, 2048, {}, {}, "qwen4", "auto", {}, {}, {}, {}, {}, {}, {}, {}},
            {"bad", "/bad.gguf", {0, 1}, -1, 4096, {}, {}, "qwen4", "auto", {}, {}, {}, {}, {}, {}, {}, {}},
        };
        std::vector<std::string> events;
        ModelCache<FakeModel> cache(
            specs, [&](const ModelSpec &spec) -> std::unique_ptr<FakeModel>
            {
                if (spec.name == "bad")
                    throw std::runtime_error("simulated load failure");
                return std::make_unique<FakeModel>(spec.name, &events);
            });

        CHECK(cache.get() == nullptr);
        CHECK(cache.loaded_name().empty());
        CHECK(cache.contains("A"));
        CHECK(!cache.contains("missing"));
        CHECK(cache.specs().size() == 3);

        cache.ensure_loaded("A");
        CHECK(cache.loaded_name() == "A");
        CHECK(cache.get() != nullptr);
        const FakeModel *first = cache.get();
        CHECK((events == std::vector<std::string>{"load:A"}));

        // Same model is reused, even if requested through the same name again.
        cache.ensure_loaded("A");
        CHECK(cache.get() == first);
        CHECK((events == std::vector<std::string>{"load:A"}));

        // Unknown model errors before touching the resident model.
        CHECK(throws_invalid_argument([&]() { cache.ensure_loaded("missing"); }));
        CHECK(cache.loaded_name() == "A");
        CHECK(cache.get() == first);
        CHECK((events == std::vector<std::string>{"load:A"}));

        // Switching destroys the old model before constructing the new one.
        cache.ensure_loaded("B");
        CHECK(cache.loaded_name() == "B");
        CHECK(cache.get() != nullptr && cache.get()->name == "B");
        CHECK((events == std::vector<std::string>{"load:A", "destroy:A", "load:B"}));

        // A failed load leaves no resident model; a later request retries cleanly.
        bool threw = false;
        try
        {
            cache.ensure_loaded("bad");
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        CHECK(threw);
        CHECK(cache.get() == nullptr);
        CHECK(cache.loaded_name().empty());
        CHECK((events == std::vector<std::string>{"load:A", "destroy:A", "load:B",
                                                  "destroy:B"}));

        cache.ensure_loaded("A");
        CHECK(cache.loaded_name() == "A");
        CHECK(cache.get() != nullptr && cache.get()->name == "A");
        CHECK((events == std::vector<std::string>{"load:A", "destroy:A", "load:B",
                                                  "destroy:B", "load:A"}));
    }

    void test_reasoning_effort()
    {
        using nlohmann::json;
        CHECK(lajilao::server::parse_reasoning_effort(json::object()) == 8);
        CHECK(lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "off"}}) == 0);
        CHECK(lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "low"}}) == 8);
        CHECK(lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "medium"}}) == 32);
        CHECK(lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "high"}}) == 256);
        CHECK(lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "xhigh"}}) == 512);
        const std::string prompt = lajilao::server::muse_system_prompt(256);
        CHECK(prompt.find("Reasoning strength: 256.") != std::string::npos);
        CHECK(prompt.find("Valid recipients") != std::string::npos);
        bool threw = false;
        try
        {
            (void)lajilao::server::parse_reasoning_effort(json{{"reasoning_effort", "bad"}});
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        CHECK(threw);
    }

    void test_muse_channels()
    {
        std::string reasoning, content;
        lajilao::server::split_muse_channels(
            " to=self<|message|>plan it<|eom|> to=user<|message|>Final answer<|eot|>",
            reasoning, content);
        CHECK(reasoning == "plan it");
        CHECK(content == "Final answer");

        lajilao::server::split_muse_channels(
            "<|start|>assistant to=user<|message|>Hello<|eot|>", reasoning, content);
        CHECK(reasoning.empty());
        CHECK(content == "Hello");

        lajilao::server::split_muse_channels("plain response", reasoning, content);
        CHECK(reasoning.empty());
        CHECK(content == "plain response");

        lajilao::server::split_muse_channels(" to=se", reasoning, content);
        CHECK(reasoning.empty());
        CHECK(content.empty());
        lajilao::server::split_muse_channels(" to=self<|message|>thinking", reasoning, content);
        CHECK(reasoning == "thinking");
        CHECK(content.empty());
    }

    void test_parse_chat_messages()
    {
        // Standard OpenAI string content.
        nlohmann::json plain = {
            {"messages", {
                {{"role", "system"}, {"content", "Be helpful."}},
                {{"role", "user"}, {"content", "hi"}},
            }},
        };
        auto msgs = lajilao::server::parse_chat_messages(plain);
        CHECK(msgs.size() == 2);
        CHECK(msgs[0].role == "system" && msgs[0].content == "Be helpful.");
        CHECK(msgs[1].role == "user" && msgs[1].content == "hi");

        // pi sends user content as an array of text parts.
        nlohmann::json blocks = {
            {"messages", {
                {{"role", "user"},
                 {"content", {{{"type", "text"}, {"text", "你好"}}}}},
            }},
        };
        msgs = lajilao::server::parse_chat_messages(blocks);
        CHECK(msgs.size() == 1);
        CHECK(msgs[0].role == "user" && msgs[0].content == "你好");

        // Multiple text parts are concatenated in order.
        nlohmann::json multi = {
            {"messages", {
                {{"role", "user"},
                 {"content", {
                     {{"type", "text"}, {"text", "hello "}},
                     {{"type", "text"}, {"text", "world"}},
                 }}},
            }},
        };
        msgs = lajilao::server::parse_chat_messages(multi);
        CHECK(msgs.size() == 1 && msgs[0].content == "hello world");

        // Malformed messages still fail.
        nlohmann::json bad = {
            {"messages", {{{"role", "user"}, {"content", 123}}}},
        };
        bool threw = false;
        try
        {
            (void)lajilao::server::parse_chat_messages(bad);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        CHECK(threw);
    }

    void test_tools_prompt_and_render()
    {
        using namespace lajilao::server;
        nlohmann::json body = {
            {"tools", {{
                {"type", "function"},
                {"function", {
                    {"name", "bash"},
                    {"description", "Run shell commands"},
                    {"parameters", {
                        {"type", "object"},
                        {"properties", {
                            {"command", {{"type", "string"}}},
                        }},
                    }},
                }},
            }}},
        };
        const auto tools = parse_tools(body);
        CHECK(tools.size() == 1);
        CHECK(tools[0].name == "bash");
        CHECK(tools[0].description == "Run shell commands");

        const std::string sys = muse_system_prompt(32, tools, "Use tools wisely.");
        CHECK(sys.find("Use tools wisely.") != std::string::npos);
        CHECK(sys.find("<atem:function_calls>") != std::string::npos);
        CHECK(sys.find("\"name\": \"bash\"") != std::string::npos);
        CHECK(sys.find("\"additionalProperties\":false") != std::string::npos);
        CHECK(sys.find("\"tool\" or \"[tool name]\"") != std::string::npos);

        ChatMessage assistant;
        assistant.role = "assistant";
        assistant.reasoning_content = "need shell";
        assistant.tool_calls.push_back(ToolCall{"call_1", "bash", "{\"command\":\"ls -la\"}"});
        ChatMessage tool_msg;
        tool_msg.role = "tool";
        tool_msg.content = "a.txt";
        tool_msg.tool_call_id = "call_1";
        const std::string prompt = render_chat_prompt({
            ChatMessage{"user", "list files", "", {}, "", ""},
            assistant,
            tool_msg,
            ChatMessage{"user", "now explain", "", {}, "", ""},
        });
        CHECK(prompt.find("<|start|>assistant to=self<|message|>need shell<|eom|>") !=
              std::string::npos);
        CHECK(prompt.find(
                  "<|start|>assistant to=bash<|message|><atem:function_calls>\n"
                  "<atem:invoke name=\"bash\">\n"
                  "<atem:parameter name=\"command\">ls -la</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls><|eot|>") != std::string::npos);
        CHECK(prompt.find("<|start|>tool bash<|message|><tool_output name=\"bash\">\n"
                          "a.txt\n</tool_output><|eot|>") != std::string::npos);
    }

    void test_parse_chat_messages_tool_history()
    {
        nlohmann::json body = {
            {"messages", {
                {{"role", "user"}, {"content", "list files"}},
                {{"role", "assistant"},
                 {"content", nullptr},
                 {"reasoning_content", "need bash"},
                 {"tool_calls", {{
                     {"id", "call_1"},
                     {"type", "function"},
                     {"function", {
                         {"name", "bash"},
                         {"arguments", "{\"command\":\"ls\"}"},
                     }},
                 }}}},
                {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "a.txt"}},
            }},
        };
        const auto msgs = lajilao::server::parse_chat_messages(body);
        CHECK(msgs.size() == 3);
        CHECK(msgs[1].role == "assistant");
        CHECK(msgs[1].content.empty());
        CHECK(msgs[1].reasoning_content == "need bash");
        CHECK(msgs[1].tool_calls.size() == 1);
        CHECK(msgs[1].tool_calls[0].id == "call_1");
        CHECK(msgs[1].tool_calls[0].name == "bash");
        CHECK(msgs[1].tool_calls[0].arguments == "{\"command\":\"ls\"}");
        CHECK(msgs[2].role == "tool");
        CHECK(msgs[2].tool_call_id == "call_1");
        CHECK(msgs[2].content == "a.txt");
    }

    void test_parse_chat_output_tools()
    {
        using namespace lajilao::server;
        std::vector<ToolDefinition> tools;
        ToolDefinition bash;
        bash.name = "bash";
        bash.description = "Run shell";
        bash.parameters = {
            {"type", "object"},
            {"properties", {
                {"command", {{"type", "string"}}},
                {"limit", {{"type", "integer"}}},
            }},
        };
        tools.push_back(bash);

        ChatOutput out = parse_chat_output(
            " to=self<|message|>plan<|eom|>"
            " to=commentary<|message|>working<|eom|>"
            " to=bash<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"bash\">\n"
            "<atem:parameter name=\"command\">ls -la</atem:parameter>\n"
            "<atem:parameter name=\"limit\">5</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>",
            tools);
        CHECK(out.reasoning == "plan");
        CHECK(out.content == "working");
        CHECK(out.tool_calls.size() == 1);
        CHECK(out.tool_calls[0].name == "bash");
        CHECK(!out.tool_calls[0].id.empty());
        const auto args = nlohmann::json::parse(out.tool_calls[0].arguments);
        CHECK(args.at("command") == "ls -la");
        CHECK(args.at("limit") == 5);

        // atem emitted inside the visible channel is still extracted.
        ChatOutput embedded = parse_chat_output(
            " to=user<|message|>先看看<atem:function_calls>\n"
            "<atem:invoke name=\"bash\">\n"
            "<atem:parameter name=\"command\">pwd</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>",
            tools);
        CHECK(embedded.content == "先看看");
        CHECK(embedded.tool_calls.size() == 1);

        // Without tool definitions, atem stays plain text content.
        ChatOutput plain = parse_chat_output(
            " to=user<|message|>hello<|eot|>", {});
        CHECK(plain.content == "hello");
        CHECK(plain.tool_calls.empty());
    }

    void test_qwen4_chat_template_and_parser()
    {
        using namespace lajilao::server;
        const ChatMessage user{"user", "What is the weather in Paris?", "", {}, "", ""};
        CHECK(render_qwen4_chat_prompt({user}, 256) ==
              "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
              "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n"
              "<|im_start|>assistant\n<think>");
        CHECK(render_qwen4_chat_prompt({user}, 0) ==
              "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
              "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n"
              "<|im_start|>assistant\n<think></think>");
        CHECK(render_qwen4_chat_prompt({user}, 32).find(
                  "Reasoning effort is set to high.") != std::string::npos);

        std::vector<ToolDefinition> tools;
        ToolDefinition bash;
        bash.name = "bash";
        bash.description = "Run shell";
        bash.parameters = {{"type", "object"},
                           {"properties", {{"command", {{"type", "string"}}},
                                           {"limit", {{"type", "integer"}}}}}};
        tools.push_back(bash);
        const std::string tp = render_qwen4_chat_prompt({user}, 256, tools);
        CHECK(tp.find("# Tools") != std::string::npos);
        CHECK(tp.find("<tools>\n{\"type\": \"function\"") != std::string::npos);
        CHECK(tp.find("<function={function-name}>") != std::string::npos);

        ChatMessage assistant;
        assistant.role = "assistant";
        assistant.reasoning_content = "need shell";
        assistant.content = "checking";
        assistant.tool_calls.push_back(ToolCall{"call_1", "bash", "{\"command\":\"ls -la\"}"});
        ChatMessage tool_msg;
        tool_msg.role = "tool";
        tool_msg.content = "a.txt";
        ChatMessage user2{"user", "next", "", {}, "", ""};
        const std::string hp = render_qwen4_chat_prompt({user, assistant, tool_msg, user2}, 8);
        CHECK(hp.find("Reasoning effort is set to low.") != std::string::npos);
        CHECK(hp.find("<|im_start|>assistant\n<think>need shell</think>checking"
                      "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n"
                      "</parameter>\n</function>\n</tool_call><|im_end|>\n"
                      "<|im_start|>tool\na.txt\n<|im_end|>\n") != std::string::npos);

        ChatOutput out = parse_qwen4_chat_output(
            "<think>plan</think>answer\n"
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
            "<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>",
            tools, true);
        CHECK(out.reasoning == "plan");
        CHECK(out.content == "answer\n");
        CHECK(out.tool_calls.size() == 1);
        CHECK(out.tool_calls[0].name == "bash");
        const auto args = nlohmann::json::parse(out.tool_calls[0].arguments);
        CHECK(args.at("command") == "ls -la");
        CHECK(args.at("limit") == 5);

        ChatOutput partial = parse_qwen4_chat_output("<think>still thinking", tools, true);
        CHECK(partial.reasoning == "still thinking");
        CHECK(partial.content.empty());
        CHECK(partial.tool_calls.empty());
        ChatOutput mid = parse_qwen4_chat_output(
            "<think>done</think>visible<tool_call>\n<function=bash>\n", tools, true);
        CHECK(mid.reasoning == "done");
        CHECK(mid.content == "visible");
        CHECK(mid.tool_calls.empty());
        ChatOutput off = parse_qwen4_chat_output("visible answer", tools, false);
        CHECK(off.reasoning.empty());
        CHECK(off.content == "visible answer");
    }

    void test_monitor_prefill_progress()
    {
        using namespace lajilao::server;
        MonitorStore monitor;
        const std::string id = monitor.begin("POST", "/v1/completions", "qwen4", false, "hi",
                                             "{}");
        monitor.mark_started(id);
        // 20 of 100 prompt tokens came from the prefix KV cache.
        monitor.set_phase(id, "prefill", 100, 0, 20);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        monitor.set_prefill_progress(id, 60, 100);
        const auto live = monitor.current_inference();
        CHECK(live["active"] == true);
        CHECK(live["phase"] == "prefill");
        CHECK(live["prefill_done_tokens"] == 60);
        CHECK(live["prefill_total_tokens"] == 100);
        CHECK(live["prefill_tokens"] == 40);
        CHECK(live["prefill_speed_tps"].is_number());
        CHECK(live["prefill_finished"] == false);

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        monitor.set_phase(id, "decode", 100, 1);
        const auto record = monitor.get(id);
        CHECK(record["prefill_s"].is_number());
        CHECK(record["prefill_tps"].is_number());
        CHECK(record["prefill_done_tokens"] == 100);
        CHECK(record["prefill_tokens"] == 80);

        // Baseline progress (DFlash2 path discovers its reusable prefix internally).
        const std::string id2 = monitor.begin("POST", "/v1/completions", "glimmer", false,
                                              "hi", "{}");
        monitor.mark_started(id2);
        monitor.set_phase(id2, "prefill", 100, 0);
        monitor.set_prefill_progress(id2, 30, 100, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        monitor.set_prefill_progress(id2, 70, 100);
        const auto live2 = monitor.current_inference();
        CHECK(live2["prefill_done_tokens"] == 70);
        CHECK(live2["prefill_tokens"] == 40);
        CHECK(live2["prefill_total_tokens"] == 100);
        monitor.set_phase(id2, "decode", 100, 0);
        monitor.finish(id2, 200,
                       nlohmann::json{{"prompt_tokens", 100}, {"completion_tokens", 0}},
                       "stop", "", "", "");
        const auto summary = monitor.summary();
        CHECK(summary["average_prefill_tps"].is_number());
        CHECK(summary["average_prefill_tps"].get<double>() > 0.0);
    }

    void test_parse_params()
    {
        nlohmann::json body = {
            {"prompt", "hi"},
            {"max_tokens", 8},
            {"temperature", 0.5},
            {"top_p", 0.9},
            {"stream", true},
            {"stop", {"END", "##"}},
        };
        auto p = lajilao::server::parse_generation_params(body);
        CHECK(p.max_tokens == 8);
        CHECK(std::fabs(p.temperature - 0.5f) < 1e-6f);
        CHECK(std::fabs(p.top_p - 0.9f) < 1e-6f);
        CHECK(p.stream);
        CHECK(p.stop.size() == 2 && p.stop[0] == "END");

        CHECK(p.temperature_set && p.top_p_set && !p.top_k_set);

        // Omitted sampling fields take the model's official defaults; explicit
        // request values (including temperature 0 = greedy) are preserved.
        lajilao::server::apply_sampling_defaults(p, 1.0f, 0.95f, 20);
        CHECK(std::fabs(p.temperature - 0.5f) < 1e-6f);
        CHECK(std::fabs(p.top_p - 0.9f) < 1e-6f);
        CHECK(p.top_k == 20);

        nlohmann::json greedy = {{"prompt", "hi"}, {"temperature", 0}};
        auto pg = lajilao::server::parse_generation_params(greedy);
        CHECK(pg.temperature_set && !pg.top_p_set && !pg.top_k_set);
        lajilao::server::apply_sampling_defaults(pg, 1.0f, 0.95f, 64);
        CHECK(pg.temperature == 0.0f);
        CHECK(std::fabs(pg.top_p - 0.95f) < 1e-6f);
        CHECK(pg.top_k == 64);

        nlohmann::json only_k = {{"prompt", "hi"}, {"top_k", 7}};
        auto pk = lajilao::server::parse_generation_params(only_k);
        CHECK(!pk.temperature_set && !pk.top_p_set && pk.top_k_set);
        lajilao::server::apply_sampling_defaults(pk, 0.6f, 0.95f, 20);
        CHECK(std::fabs(pk.temperature - 0.6f) < 1e-6f);
        CHECK(pk.top_k == 7);

        nlohmann::json stop_str = {{"stop", "###"}};
        const auto p2 = lajilao::server::parse_generation_params(stop_str);
        CHECK(p2.stop.size() == 1 && p2.stop[0] == "###");

        // OpenAI-compatible clients (e.g. pi) send max_completion_tokens.
        nlohmann::json mct = {{"max_completion_tokens", 16}};
        CHECK(lajilao::server::parse_generation_params(mct).max_tokens == 16);
        nlohmann::json both = {{"max_tokens", 8}, {"max_completion_tokens", 16}};
        CHECK(lajilao::server::parse_generation_params(both).max_tokens == 16);

        bool threw = false;
        try
        {
            nlohmann::json bad = {{"max_tokens", -1}};
            (void)lajilao::server::parse_generation_params(bad);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        CHECK(threw);

        threw = false;
        try
        {
            nlohmann::json bad = {{"max_completion_tokens", 0}};
            (void)lajilao::server::parse_generation_params(bad);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        CHECK(threw);

        threw = false;
        try
        {
            nlohmann::json bad = {{"temperature", -1}};
            (void)lajilao::server::parse_generation_params(bad);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        CHECK(threw);
    }

    void test_gpu_control_request()
    {
        using lajilao::server::GpuControlRequest;
        using lajilao::server::parse_gpu_control_request;
        GpuControlRequest req;
        std::string error;

        CHECK(parse_gpu_control_request(
            R"({"gpu":0,"power_limit_w":280,"clock_mhz":1800,"fan_percent":60})", req, error));
        CHECK(!req.all && req.gpu == 0);
        CHECK(req.power.present && !req.power.automatic && req.power.value == 280.0);
        CHECK(req.clock.present && !req.clock.automatic && req.clock.value == 1800.0);
        CHECK(req.fan.present && !req.fan.automatic && req.fan.value == 60.0);

        CHECK(parse_gpu_control_request(R"({"gpu":"all","power_limit_w":null})", req, error));
        CHECK(req.all && req.power.present && req.power.automatic);
        CHECK(!req.clock.present && !req.fan.present);

        CHECK(parse_gpu_control_request(R"({"gpu":1,"fan_percent":0})", req, error));
        CHECK(req.fan.present && req.fan.value == 0.0 && !req.clock.present);

        CHECK(!parse_gpu_control_request("not json", req, error));
        CHECK(!error.empty());
        CHECK(!parse_gpu_control_request(R"({"power_limit_w":200})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":"0","power_limit_w":200})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":-1,"power_limit_w":200})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":0})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":0,"fan_percent":101})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":0,"fan_percent":-1})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":0,"power_limit_w":"high"})", req, error));
        CHECK(!parse_gpu_control_request(R"({"gpu":0,"clock_mhz":12.5})", req, error));
    }
}

int main()
{
    test_render_chat();
    test_reasoning_effort();
    test_muse_channels();
    test_stop_sequence();
    test_stream_emit_limit();
    test_sampling();
    test_job_queue();
    test_parse_models_config();
    test_single_model_config();
    test_model_cache();
    test_parse_chat_messages();
    test_tools_prompt_and_render();
    test_parse_chat_messages_tool_history();
    test_parse_chat_output_tools();
    test_qwen4_chat_template_and_parser();
    test_monitor_prefill_progress();
    test_parse_params();
    test_gpu_control_request();
    std::cout << (g_failures == 0 ? "OK" : "FAILED") << " (" << g_checks << " checks, "
              << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
