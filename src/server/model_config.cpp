#include "lajilao/server/model_config.hpp"

#include <stdexcept>

namespace lajilao::server
{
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
                                     const std::string &fallback_dflash)
    {
        validate_fallbacks(fallback_gpus, fallback_context);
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
            if (entry.contains("dflash"))
            {
                const auto &value = entry.at("dflash");
                if (value.is_null())
                    spec.dflash.clear();
                else if (value.is_string())
                    spec.dflash = value.get<std::string>();
                else
                    throw std::invalid_argument("model '" + name +
                                                "': 'dflash' must be a string or null");
            }
            else
            {
                spec.dflash = fallback_dflash;
            }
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
                                     int split, int context, const std::string &dflash)
    {
        if (path.empty())
            throw std::invalid_argument("model path must not be empty");
        validate_fallbacks(gpus, context);
        ModelsConfig config;
        ModelSpec spec;
        spec.name = path;
        spec.path = path;
        spec.gpus = gpus;
        spec.split = split;
        spec.context = context;
        spec.dflash = dflash;
        config.models.push_back(std::move(spec));
        config.default_model = path;
        return config;
    }

} // namespace lajilao::server
