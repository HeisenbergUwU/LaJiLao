#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace lajilao::server
{

    // Official recommended sampling hyperparameters for a model backend:
    //   qwen4    : temperature 1.0, top_p 0.95, top_k 20  (thinking-mode default)
    //   glimmer  : temperature 1.0, top_p 0.95, top_k 64
    //   cascade3 : temperature 1.0, top_p 0.95, top_k 0 (disabled)
    //   minicpm_o: temperature 0.6, top_p 0.95, top_k 20 (Thinker text default)
    struct SamplingDefaults
    {
        double temperature = 1.0;
        double top_p = 0.95;
        int top_k = 0;
    };

    SamplingDefaults recommended_sampling_defaults(const std::string &backend);

    struct ModelSpec
    {
        std::string name;
        std::string path;
        std::vector<int> gpus;
        int split = -1;
        int context = 4096;
        // Optional DFlash2 draft GGUF. Empty disables speculative decoding.
        std::string dflash;
        // Qwen4 PLE shard path (required when backend is "qwen4").
        std::string ple;
        // "qwen4" (default), "glimmer", "minicpm_o" or "cascade3".
        std::string backend = "qwen4";
        // "auto" (detect from the model's chat template), or an explicit
        // "qwen4" / "glimmer" / "cascade3" codec override.
        std::string chat_template_codec = "auto";
        // Qwen4 speculative decode options: spec=-1 keeps backend default (7);
        // lookup=false disables suffix-lookup drafting.
        int spec = -1;
        bool lookup = true;
        // MiniCPM-o full-duplex audio assets. `audio` is the Whisper audio
        // encoder/projector GGUF; `tts`/`tts_projector` enable Talker codes;
        // `token2wav` is the token2wav-gguf directory for 24 kHz output.
        std::string audio;
        std::string audio_projector;
        std::string tts;
        std::string tts_projector;
        std::string token2wav;
        // Per-model sampling defaults; initialized from the backend's official
        // recommendations and overridable in models JSON with "temperature",
        // "top_p" and "top_k".
        SamplingDefaults sampling;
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
    // inherits fallback_dflash; null or "" explicitly disables DFlash2. An omitted
    // `backend` inherits fallback_backend (default "qwen4"); an omitted `ple`
    // inherits fallback_ple. An omitted `chat_template_codec` inherits
    // fallback_chat_template_codec (default "auto").
    ModelsConfig parse_models_config(const nlohmann::ordered_json &root,
                                     const std::vector<int> &fallback_gpus,
                                     int fallback_split, int fallback_context,
                                     const std::string &default_override = {},
                                     const std::string &fallback_dflash = {},
                                     const std::string &fallback_backend = "qwen4",
                                     const std::string &fallback_ple = {},
                                     const std::string &fallback_chat_template_codec = "auto");

    // Legacy single-model mode: the model is named by its path and is the default.
    ModelsConfig single_model_config(const std::string &path, const std::vector<int> &gpus,
                                     int split, int context,
                                     const std::string &dflash = {},
                                     const std::string &ple = {},
                                     const std::string &backend = "qwen4",
                                     const std::string &chat_template_codec = "auto",
                                     const std::string &audio = {},
                                     const std::string &audio_projector = {},
                                     const std::string &tts = {},
                                     const std::string &tts_projector = {},
                                     const std::string &token2wav = {});

} // namespace lajilao::server
