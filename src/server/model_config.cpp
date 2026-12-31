#include "lajilao/server/model_config.hpp"

#include <cmath>
#include <stdexcept>

namespace lajilao::server
{
    SamplingDefaults recommended_sampling_defaults(const std::string &backend)
    {
        if (backend == "qwen4")
            return {1.0, 0.95, 20};
        if (backend == "glimmer")
            return {1.0, 0.95, 64};
        if (backend == "cascade3")
            return {1.0, 0.95, 0};
        if (backend == "minicpm_o")
            return {0.6, 0.95, 20};
        return {1.0, 1.0, 0};
    }

    namespace
    {
        bool is_integer(const nlohmann::ordered_json &value)
        {
            return value.is_number_integer() && !value.is_boolean();
        }

        std::vector<int> parse_gpus(const nlohmann::ordered_json &value, const std::string &name)
        {
            if (!value.is_array() || value.empty() || value.size() > 2)
                throw std::invalid_argument("model '" + name +
                                            "': gpus must be an array of one or two device ids");
            std::vector<int> gpus;
            gpus.reserve(value.size());
            for (const auto &item : value)
            {
                if (!is_integer(item) || item.get<int>() < 0)
                    throw std::invalid_argument("model '" + name +
                                                "': gpus entries must be non-negative integers");
                gpus.push_back(item.get<int>());
            }
            return gpus;
        }

        void validate_backend(const std::string &backend, const std::string &where)
        {
            if (backend != "qwen4" && backend != "glimmer" && backend != "minicpm_o" &&
                backend != "cascade3")
                throw std::invalid_argument(
                    where + ": backend must be 'qwen4', 'glimmer', 'minicpm_o' or 'cascade3'");
        }

        void validate_chat_template_codec(const std::string &codec, const std::string &where)
        {
            if (codec != "auto" && codec != "qwen4" && codec != "glimmer" &&
                codec != "cascade3")
                throw std::invalid_argument(
                    where + ": chat_template_codec must be 'auto', 'qwen4', 'glimmer' or "
                            "'cascade3'");
        }

        std::string optional_string(const nlohmann::ordered_json &entry, const std::string &name,
                                    const char *key, const std::string &fallback)
        {
            if (!entry.contains(key))
                return fallback;
            const auto &value = entry.at(key);
            if (!value.is_string())
                throw std::invalid_argument("model '" + name + "': '" + key +
                                            "' must be a string");
            return value.get<std::string>();
        }

        std::string optional_nullable_string(const nlohmann::ordered_json &entry,
                                             const std::string &name, const char *key,
                                             const std::string &fallback)
        {
            if (!entry.contains(key))
                return fallback;
            const auto &value = entry.at(key);
            if (value.is_null())
                return {};
            if (value.is_string())
                return value.get<std::string>();
            throw std::invalid_argument("model '" + name + "': '" + key +
                                        "' must be a string or null");
        }

        SamplingDefaults parse_sampling_overrides(const nlohmann::ordered_json &entry,
                                                  const std::string &name,
                                                  SamplingDefaults defaults)
        {
            if (entry.contains("temperature"))
            {
                const auto &value = entry.at("temperature");
                if (!value.is_number())
                    throw std::invalid_argument("model '" + name +
                                                "': 'temperature' must be a number");
                const double temperature = value.get<double>();
                if (!std::isfinite(temperature) || temperature < 0.0 || temperature > 10.0)
                    throw std::invalid_argument(
                        "model '" + name + "': 'temperature' must be in [0, 10]");
                defaults.temperature = temperature;
            }
            if (entry.contains("top_p"))
            {
                const auto &value = entry.at("top_p");
                if (!value.is_number())
                    throw std::invalid_argument("model '" + name +
                                                "': 'top_p' must be a number");
                const double top_p = value.get<double>();
                if (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0)
                    throw std::invalid_argument(
                        "model '" + name + "': 'top_p' must be in (0, 1]");
                defaults.top_p = top_p;
            }
            if (entry.contains("top_k"))
            {
                const auto &value = entry.at("top_k");
                if (!is_integer(value))
                    throw std::invalid_argument("model '" + name +
                                                "': 'top_k' must be an integer");
                const int top_k = value.get<int>();
                if (top_k < 0 || top_k > 1024)
                    throw std::invalid_argument(
                        "model '" + name + "': 'top_k' must be in [0, 1024]");
                defaults.top_k = top_k;
            }
            return defaults;
        }

        void validate_fallbacks(const std::vector<int> &gpus, int context)
        {
            if (gpus.empty() || gpus.size() > 2)
                throw std::invalid_argument("fallback gpus must contain one or two device ids");
            for (const int gpu : gpus)
            {
                if (gpu < 0)
                    throw std::invalid_argument("fallback gpus must be non-negative integers");
            }
            if (context <= 0)
                throw std::invalid_argument("fallback context must be positive");
        }
    } // namespace

    const ModelSpec *ModelsConfig::find(const std::string &name) const
    {
        for (const auto &model : models)
        {
            if (model.name == name)
                return &model;
        }
        return nullptr;
    }

    ModelsConfig parse_models_config(const nlohmann::ordered_json &root,
                                     const std::vector<int> &fallback_gpus,
                                     int fallback_split, int fallback_context,
                                     const std::string &default_override,
                                     const std::string &fallback_dflash,
                                     const std::string &fallback_backend,
                                     const std::string &fallback_ple,
                                     const std::string &fallback_chat_template_codec)
    {
        validate_fallbacks(fallback_gpus, fallback_context);
        validate_backend(fallback_backend, "fallback");
        validate_chat_template_codec(fallback_chat_template_codec, "fallback");
        if (!root.is_object())
            throw std::invalid_argument("models config must be a JSON object");
        if (!root.contains("models") || !root.at("models").is_object())
            throw std::invalid_argument("models config must contain an object field 'models'");
        const auto &models = root.at("models");
        if (models.empty())
            throw std::invalid_argument("models config 'models' must not be empty");

        bool has_default = false;
        std::string file_default;
        if (root.contains("default_model"))
        {
            const auto &value = root.at("default_model");
            if (!value.is_string())
                throw std::invalid_argument("models config 'default_model' must be a string");
            file_default = value.get<std::string>();
            has_default = true;
        }

        ModelsConfig config;
        config.models.reserve(models.size());
        for (auto it = models.begin(); it != models.end(); ++it)
        {
            const std::string name = it.key();
            if (name.empty())
                throw std::invalid_argument("model name must not be empty");
            const auto &entry = it.value();
            if (!entry.is_object())
                throw std::invalid_argument("model '" + name + "' must be a JSON object");
            if (!entry.contains("path") || !entry.at("path").is_string() ||
                entry.at("path").get<std::string>().empty())
                throw std::invalid_argument("model '" + name +
                                            "': 'path' must be a non-empty string");

            ModelSpec spec;
            spec.name = name;
            spec.path = entry.at("path").get<std::string>();
            spec.gpus = entry.contains("gpus") ? parse_gpus(entry.at("gpus"), name)
                                               : fallback_gpus;
            if (entry.contains("split"))
            {
                if (!is_integer(entry.at("split")))
                    throw std::invalid_argument("model '" + name +
                                                "': 'split' must be an integer");
                spec.split = entry.at("split").get<int>();
            }
            else
            {
                spec.split = fallback_split;
            }
            if (entry.contains("context"))
            {
                if (!is_integer(entry.at("context")) || entry.at("context").get<int>() <= 0)
                    throw std::invalid_argument("model '" + name +
                                                "': 'context' must be a positive integer");
                spec.context = entry.at("context").get<int>();
            }
            else
            {
                spec.context = fallback_context;
            }
            spec.dflash = optional_nullable_string(entry, name, "dflash", fallback_dflash);
            spec.backend = optional_string(entry, name, "backend", fallback_backend);
            if (entry.contains("backend"))
                validate_backend(spec.backend, "model '" + name + "'");
            spec.ple = optional_nullable_string(entry, name, "ple", fallback_ple);
            spec.chat_template_codec = optional_string(entry, name, "chat_template_codec",
                                                       fallback_chat_template_codec);
            if (entry.contains("chat_template_codec"))
                validate_chat_template_codec(spec.chat_template_codec, "model '" + name + "'");
            spec.sampling =
                parse_sampling_overrides(entry, name, recommended_sampling_defaults(spec.backend));
            if (entry.contains("spec"))
            {
                if (!is_integer(entry.at("spec")) || entry.at("spec").get<int>() < 1 ||
                    entry.at("spec").get<int>() > 64)
                    throw std::invalid_argument(
                        "model '" + name + "': 'spec' must be an integer in [1, 64]");
                spec.spec = entry.at("spec").get<int>();
            }
            if (entry.contains("lookup"))
            {
                if (!entry.at("lookup").is_boolean())
                    throw std::invalid_argument("model '" + name +
                                                "': 'lookup' must be a boolean");
                spec.lookup = entry.at("lookup").get<bool>();
            }
            spec.audio = optional_nullable_string(entry, name, "audio", {});
            spec.audio_projector =
                optional_nullable_string(entry, name, "audio_projector", {});
            spec.tts = optional_nullable_string(entry, name, "tts", {});
            spec.tts_projector =
                optional_nullable_string(entry, name, "tts_projector", {});
            spec.token2wav = optional_nullable_string(entry, name, "token2wav", {});
            config.models.push_back(std::move(spec));
        }

        if (!default_override.empty())
            config.default_model = default_override;
        else if (has_default)
            config.default_model = file_default;
        else
            config.default_model = config.models.front().name;

        if (config.find(config.default_model) == nullptr)
            throw std::invalid_argument("default_model '" + config.default_model +
                                        "' is not defined in models");
        return config;
    }

    ModelsConfig single_model_config(const std::string &path, const std::vector<int> &gpus,
                                     int split, int context, const std::string &dflash,
                                     const std::string &ple, const std::string &backend,
                                     const std::string &chat_template_codec,
                                     const std::string &audio,
                                     const std::string &audio_projector, const std::string &tts,
                                     const std::string &tts_projector,
                                     const std::string &token2wav)
    {
        if (path.empty())
            throw std::invalid_argument("model path must not be empty");
        validate_fallbacks(gpus, context);
        validate_backend(backend, "single model");
        validate_chat_template_codec(chat_template_codec, "single model");
        ModelsConfig config;
        ModelSpec spec;
        spec.name = path;
        spec.path = path;
        spec.gpus = gpus;
        spec.split = split;
        spec.context = context;
        spec.dflash = dflash;
        spec.ple = ple;
        spec.backend = backend;
        spec.chat_template_codec = chat_template_codec;
        spec.sampling = recommended_sampling_defaults(backend);
        spec.audio = audio;
        spec.audio_projector = audio_projector;
        spec.tts = tts;
        spec.tts_projector = tts_projector;
        spec.token2wav = token2wav;
        config.models.push_back(std::move(spec));
        config.default_model = path;
        return config;
    }

} // namespace lajilao::server
