#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace lajilao::server
{

    struct ModelSpec
    {
        std::string name;
        std::string path;
        std::vector<int> gpus;
        int split = -1;
        int context = 4096;
        // Optional DFlash2 draft GGUF. Empty disables speculative decoding.
        std::string dflash;
    };

    struct ModelsConfig
    {
        std::vector<ModelSpec> models;
        std::string default_model;

        const ModelSpec *find(const std::string &name) const;
    };

    // Parses a multi-model config object:
    //   {"default_model": "...", "models": {"name": {"path": "...", "gpus": [0,1],
    //     "split": -1, "context": 4096, "dflash": "/path/to/draft.gguf"}}}
    // Omitted optional fields inherit the fallback values. `default_override`, when
    // non-empty, takes precedence over the file's default_model. An omitted `dflash`
    // inherits fallback_dflash; null or "" explicitly disables DFlash2.
    ModelsConfig parse_models_config(const nlohmann::ordered_json &root,
                                     const std::vector<int> &fallback_gpus,
                                     int fallback_split, int fallback_context,
                                     const std::string &default_override = {},
                                     const std::string &fallback_dflash = {});

    // Legacy single-model mode: the model is named by its path and is the default.
    ModelsConfig single_model_config(const std::string &path, const std::vector<int> &gpus,
                                     int split, int context,
                                     const std::string &dflash = {});

} // namespace lajilao::server
