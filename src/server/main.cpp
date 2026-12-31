#include <climits>
#include "lajilao/server/inference_service.hpp"
#include "lajilao/server/logo_assets.hpp"
#include "lajilao/server/monitor.hpp"
#include "lajilao/server/system_monitor.hpp"
#include "lajilao/server/web_assets.hpp"

#include "lajilao/server/chat_template.hpp"
#include "lajilao/server/gpu_control.hpp"
#include "lajilao/server/http.hpp"
#include "lajilao/server/model_config.hpp"
#include "lajilao/server/openai.hpp"
#include "lajilao/server/utf8.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fstream>
#include <nvml.h>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <vector>

namespace
{
    volatile std::sig_atomic_t g_stop = 0;
    std::atomic<uint64_t> g_request_counter{0};

    void handle_signal(int) { g_stop = 1; }

    std::string env_value(const char *name)
    {
        if (const char *env = std::getenv(name))
            if (env[0] != '\0')
                return env;
        return {};
    }

    // Default backend is Qwen4. Model paths are never hardcoded: they come
    // from flags or the backend-specific environment variables.
    std::string default_model_path(const std::string &backend)
    {
        if (backend == "qwen4")
            return env_value("LAJILAO_QWEN4_MODEL");
        if (backend == "glimmer")
            return env_value("LAJILAO_GLIMMER_MODEL");
        if (backend == "cascade3")
            return env_value("LAJILAO_CASCADE3_MODEL");
        return env_value("LAJILAO_MINICPM_O_MODEL");
    }

    std::string default_dflash_path() { return env_value("LAJILAO_DFLASH_MODEL"); }

    std::string default_ple_path() { return env_value("LAJILAO_QWEN4_PLE"); }

    void usage(const char *argv0)
    {
        std::cerr << "Usage: " << argv0
                  << " [--host 127.0.0.1] [--port 8080]\n"
                     "       [--backend qwen4|glimmer|minicpm_o|cascade3] [--model <model.gguf>] [--ple <ple.gguf>]\n"
                     "       [--audio <audio.gguf>] [--tts <tts.gguf>] [--tts-projector <proj.gguf>]\n"
                     "       [--token2wav <token2wav-gguf-dir>]\n"
                     "       [--models <models.json>] [--default-model <name>]\n"
                     "       [--chat-template-codec auto|qwen4|glimmer|cascade3]\n"
                     "       [--gpus 0,1] [--split N] [--context 4096]\n"
                     "       [--api-key <key> | --api-key-file <path>]\n"
                     "       [--dflash [draft.gguf] | --dflash-path <draft.gguf> | --no-dflash]\n"
                     "  Pure C++17 HTTP inference server with OpenAI-compatible\n"
                     "  /health, /v1/models, /v1/completions and /v1/chat/completions, plus\n"
                     "  MiniCPM-o full-duplex audio under /v1/duplex/*.\n"
                     "  Qwen4 is the default backend; pass --backend glimmer for Muse-Glimmer 1.5\n"
                     "  or --backend minicpm_o for MiniCPM-o full-duplex.\n"
                     "  Qwen4 paths come from --model/--ple or LAJILAO_QWEN4_MODEL/LAJILAO_QWEN4_PLE.\n"
                     "  MiniCPM-o paths come from flags or LAJILAO_MINICPM_O_{MODEL,AUDIO,TTS,TTS_PROJECTOR,TOKEN2WAV}.\n"
                     "  --models loads named models on demand, keeping one resident at a time.\n"
                     "  --model is legacy single-model mode; it cannot be combined with --models.\n"
                     "  chat template codec defaults to auto feature detection; set it explicitly\n"
                     "  when the embedded template is unrecognized for the selected backend.\n"
                     "  DFlash2 is auto-detected from LAJILAO_DFLASH_MODEL.\n";
    }

    std::string make_id(const char *prefix)
    {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const long long ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
        return std::string(prefix) + "-" + std::to_string(ms) + "-" +
               std::to_string(g_request_counter.fetch_add(1) + 1);
    }

    long long now_epoch_seconds()
    {
        return std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    nlohmann::json make_usage(size_t prompt_tokens, int completion_tokens,
                              int cached_tokens = 0)
    {
        nlohmann::json usage;
        usage["prompt_tokens"] = prompt_tokens;
        usage["completion_tokens"] = completion_tokens;
        usage["total_tokens"] = prompt_tokens + static_cast<size_t>(completion_tokens);
        const int cached = std::max(
            0, std::min(cached_tokens,
                        prompt_tokens > static_cast<size_t>(INT_MAX)
                            ? INT_MAX
                            : static_cast<int>(prompt_tokens)));
        const double hit_rate =
            prompt_tokens > 0 ? static_cast<double>(cached) /
                                    static_cast<double>(prompt_tokens)
                              : 0.0;
        usage["prompt_tokens_details"] = {
            {"cached_tokens", cached},
            {"cache_hit_rate", hit_rate},
        };
        return usage;
    }

    std::string base64_encode(const uint8_t *data, size_t size)
    {
        static const char kTable[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((size + 2) / 3) * 4);
        size_t i = 0;
        while (i + 3 <= size)
        {
            const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                               (static_cast<uint32_t>(data[i + 1]) << 8) |
                               static_cast<uint32_t>(data[i + 2]);
            out.push_back(kTable[(v >> 18) & 63]);
            out.push_back(kTable[(v >> 12) & 63]);
            out.push_back(kTable[(v >> 6) & 63]);
            out.push_back(kTable[v & 63]);
            i += 3;
        }
        if (i < size)
        {
            const uint32_t v = static_cast<uint32_t>(data[i]) << 16 |
                               (i + 1 < size ? static_cast<uint32_t>(data[i + 1]) << 8 : 0);
            out.push_back(kTable[(v >> 18) & 63]);
            out.push_back(kTable[(v >> 12) & 63]);
            out.push_back(i + 1 < size ? kTable[(v >> 6) & 63] : '=');
            out.push_back('=');
        }
        return out;
    }

    lajilao::server::ModelsConfig load_models_config(
        const std::string &models_path, const std::string &legacy_model_path,
        const std::string &default_model_override, const std::vector<int> &fallback_gpus,
        int fallback_split, int fallback_context, const std::string &fallback_dflash,
        const std::string &fallback_backend, const std::string &fallback_ple,
        const std::string &fallback_chat_template_codec,
        const std::string &fallback_audio = {},
        const std::string &fallback_audio_projector = {},
        const std::string &fallback_tts = {},
        const std::string &fallback_tts_projector = {},
        const std::string &fallback_token2wav = {})
    {
        using namespace lajilao::server;
        ModelsConfig config;
        if (!models_path.empty())
        {
            if (!legacy_model_path.empty())
                throw std::runtime_error("--model cannot be combined with --models");
            std::ifstream file(models_path);
            if (!file)
                throw std::runtime_error("cannot open models config: " + models_path);
            nlohmann::ordered_json root;
            try
            {
                file >> root;
            }
            catch (const std::exception &e)
            {
                throw std::runtime_error("failed to parse models config '" + models_path +
                                         "': " + e.what());
            }
            config = parse_models_config(root, fallback_gpus, fallback_split, fallback_context,
                                         default_model_override, fallback_dflash,
                                         fallback_backend, fallback_ple,
                                         fallback_chat_template_codec);
        }
        else
        {
            if (!default_model_override.empty())
                throw std::runtime_error("--default-model requires --models");
            const std::string path = legacy_model_path.empty()
                                         ? default_model_path(fallback_backend)
                                         : legacy_model_path;
            if (path.empty())
                throw std::runtime_error(
                    "no model found: pass --model or --models, or set " +
                    std::string(fallback_backend == "qwen4"
                                    ? "LAJILAO_QWEN4_MODEL"
                                    : (fallback_backend == "glimmer"
                                           ? "LAJILAO_GLIMMER_MODEL"
                                           : (fallback_backend == "cascade3"
                                                  ? "LAJILAO_CASCADE3_MODEL"
                                                  : "LAJILAO_MINICPM_O_MODEL"))));
            config = single_model_config(path, fallback_gpus, fallback_split, fallback_context,
                                         fallback_dflash, fallback_ple, fallback_backend,
                                         fallback_chat_template_codec, fallback_audio,
                                         fallback_audio_projector, fallback_tts,
                                         fallback_tts_projector, fallback_token2wav);
        }
        for (const auto &model : config.models)
        {
            if (model.backend == "qwen4" && model.ple.empty())
                throw std::runtime_error("model '" + model.name +
                                         "': Qwen4 requires --ple, models JSON 'ple', or "
                                         "LAJILAO_QWEN4_PLE");
        }
        return config;
    }

    nlohmann::json make_sse_chunk(bool chat, const std::string &id, long long created,
                                  const std::string &model_name, const std::string &delta,
                                  const std::string &finish_reason, bool first_role,
                                  bool reasoning = false)
    {
        nlohmann::json choice;
        choice["index"] = 0;
        if (chat)
        {
            nlohmann::json delta_obj;
            if (first_role)
                delta_obj["role"] = "assistant";
            if (!delta.empty() || !first_role)
            {
                const std::string safe_delta = lajilao::server::utf8_sanitize(delta);
                if (reasoning)
                    delta_obj["reasoning_content"] = safe_delta;
                else
                    delta_obj["content"] = safe_delta;
            }
            choice["delta"] = std::move(delta_obj);
        }
        else
        {
            choice["text"] = lajilao::server::utf8_sanitize(delta);
        }
        if (finish_reason.empty())
            choice["finish_reason"] = nullptr;
        else
            choice["finish_reason"] = finish_reason;

        nlohmann::json chunk;
        chunk["id"] = id;
        chunk["object"] = chat ? "chat.completion.chunk" : "text_completion";
        chunk["created"] = created;
        chunk["model"] = model_name;
        chunk["choices"] = nlohmann::json::array({std::move(choice)});
        return chunk;
    }

    // Emits all tool calls of a streamed response as one OpenAI delta chunk
    // before the final finish_reason="tool_calls" chunk.
    nlohmann::json make_sse_tool_calls_chunk(const std::string &id, long long created,
                                              const std::string &model_name,
                                              const std::vector<lajilao::server::ToolCall> &calls)
    {
        nlohmann::json deltas = nlohmann::json::array();
        for (size_t i = 0; i < calls.size(); ++i)
        {
            nlohmann::json delta;
            delta["index"] = i;
            delta["id"] = lajilao::server::utf8_sanitize(calls[i].id);
            delta["type"] = "function";
            delta["function"] = {
                {"name", lajilao::server::utf8_sanitize(calls[i].name)},
                {"arguments", lajilao::server::utf8_sanitize(calls[i].arguments)}};
            deltas.push_back(std::move(delta));
        }
        nlohmann::json choice;
        choice["index"] = 0;
        choice["delta"] = {{"tool_calls", std::move(deltas)}};
        choice["finish_reason"] = nullptr;
        nlohmann::json chunk;
        chunk["id"] = id;
        chunk["object"] = "chat.completion.chunk";
        chunk["created"] = created;
        chunk["model"] = model_name;
        chunk["choices"] = nlohmann::json::array({std::move(choice)});
        return chunk;
    }

    struct NvmlApi
    {
        bool ok = false;
        nvmlReturn_t (*init)() = nullptr;
        nvmlReturn_t (*device_count)(unsigned int *) = nullptr;
        nvmlReturn_t (*handle_by_index)(unsigned int, nvmlDevice_t *) = nullptr;
        nvmlReturn_t (*utilization)(nvmlDevice_t, nvmlUtilization_t *) = nullptr;
        nvmlReturn_t (*temperature)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int *) = nullptr;
        nvmlReturn_t (*power)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*pcie_gen)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*pcie_width)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*max_pcie_gen)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*max_pcie_width)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*p2p_status)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t,
                                   nvmlGpuP2PStatus_t *) = nullptr;
        nvmlReturn_t (*topo_ancestor)(nvmlDevice_t, nvmlDevice_t,
                                      nvmlGpuTopologyLevel_t *) = nullptr;
        nvmlReturn_t (*nvlink_state)(nvmlDevice_t, unsigned int, nvmlEnableState_t *) = nullptr;
        nvmlReturn_t (*nvlink_remote_pci)(nvmlDevice_t, unsigned int, nvmlPciInfo_t *) = nullptr;
        const char *(*error_string)(nvmlReturn_t) = nullptr;
        nvmlReturn_t (*power_limit)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*power_default_limit)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*power_limit_constraints)(nvmlDevice_t, unsigned int *, unsigned int *) = nullptr;
        nvmlReturn_t (*set_power_limit)(nvmlDevice_t, unsigned int) = nullptr;
        nvmlReturn_t (*clock_info)(nvmlDevice_t, nvmlClockType_t, unsigned int *) = nullptr;
        nvmlReturn_t (*max_clock_info)(nvmlDevice_t, nvmlClockType_t, unsigned int *) = nullptr;
        nvmlReturn_t (*set_gpu_locked_clocks)(nvmlDevice_t, unsigned int, unsigned int) = nullptr;
        nvmlReturn_t (*reset_gpu_locked_clocks)(nvmlDevice_t) = nullptr;
        nvmlReturn_t (*fan_speed)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*num_fans)(nvmlDevice_t, unsigned int *) = nullptr;
        nvmlReturn_t (*set_fan_speed)(nvmlDevice_t, unsigned int, unsigned int) = nullptr;
        nvmlReturn_t (*set_default_fan_speed)(nvmlDevice_t, unsigned int) = nullptr;
    };

    NvmlApi &nvml_api()
    {
        static NvmlApi api = []()
        {
            NvmlApi out;
            void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
            if (!lib)
                return out;
            auto sym = [&](const char *name) { return dlsym(lib, name); };
            out.init = reinterpret_cast<decltype(out.init)>(sym("nvmlInit_v2"));
            out.device_count =
                reinterpret_cast<decltype(out.device_count)>(sym("nvmlDeviceGetCount_v2"));
            out.handle_by_index =
                reinterpret_cast<decltype(out.handle_by_index)>(sym("nvmlDeviceGetHandleByIndex_v2"));
            out.utilization =
                reinterpret_cast<decltype(out.utilization)>(sym("nvmlDeviceGetUtilizationRates"));
            out.temperature =
                reinterpret_cast<decltype(out.temperature)>(sym("nvmlDeviceGetTemperature"));
            out.power = reinterpret_cast<decltype(out.power)>(sym("nvmlDeviceGetPowerUsage"));
            out.pcie_gen = reinterpret_cast<decltype(out.pcie_gen)>(
                sym("nvmlDeviceGetCurrPcieLinkGeneration"));
            out.pcie_width = reinterpret_cast<decltype(out.pcie_width)>(
                sym("nvmlDeviceGetCurrPcieLinkWidth"));
            out.max_pcie_gen = reinterpret_cast<decltype(out.max_pcie_gen)>(
                sym("nvmlDeviceGetMaxPcieLinkGeneration"));
            out.max_pcie_width = reinterpret_cast<decltype(out.max_pcie_width)>(
                sym("nvmlDeviceGetMaxPcieLinkWidth"));
            out.p2p_status =
                reinterpret_cast<decltype(out.p2p_status)>(sym("nvmlDeviceGetP2PStatus"));
            out.topo_ancestor = reinterpret_cast<decltype(out.topo_ancestor)>(
                sym("nvmlDeviceGetTopologyCommonAncestor"));
            out.nvlink_state =
                reinterpret_cast<decltype(out.nvlink_state)>(sym("nvmlDeviceGetNvLinkState"));
            out.nvlink_remote_pci = reinterpret_cast<decltype(out.nvlink_remote_pci)>(
                sym("nvmlDeviceGetNvLinkRemotePciInfo_v2"));
            out.error_string =
                reinterpret_cast<decltype(out.error_string)>(sym("nvmlErrorString"));
            out.power_limit =
                reinterpret_cast<decltype(out.power_limit)>(sym("nvmlDeviceGetPowerManagementLimit"));
            out.power_default_limit = reinterpret_cast<decltype(out.power_default_limit)>(
                sym("nvmlDeviceGetPowerManagementDefaultLimit"));
            out.power_limit_constraints = reinterpret_cast<decltype(out.power_limit_constraints)>(
                sym("nvmlDeviceGetPowerManagementLimitConstraints"));
            out.set_power_limit = reinterpret_cast<decltype(out.set_power_limit)>(
                sym("nvmlDeviceSetPowerManagementLimit"));
            out.clock_info = reinterpret_cast<decltype(out.clock_info)>(
                sym("nvmlDeviceGetClockInfo"));
            out.max_clock_info = reinterpret_cast<decltype(out.max_clock_info)>(
                sym("nvmlDeviceGetMaxClockInfo"));
            out.set_gpu_locked_clocks = reinterpret_cast<decltype(out.set_gpu_locked_clocks)>(
                sym("nvmlDeviceSetGpuLockedClocks"));
            out.reset_gpu_locked_clocks = reinterpret_cast<decltype(out.reset_gpu_locked_clocks)>(
                sym("nvmlDeviceResetGpuLockedClocks"));
            out.fan_speed = reinterpret_cast<decltype(out.fan_speed)>(sym("nvmlDeviceGetFanSpeed"));
            out.num_fans = reinterpret_cast<decltype(out.num_fans)>(sym("nvmlDeviceGetNumFans"));
            out.set_fan_speed =
                reinterpret_cast<decltype(out.set_fan_speed)>(sym("nvmlDeviceSetFanSpeed_v2"));
            out.set_default_fan_speed = reinterpret_cast<decltype(out.set_default_fan_speed)>(
                sym("nvmlDeviceSetDefaultFanSpeed_v2"));
            if (!out.init || !out.device_count || !out.handle_by_index || !out.utilization ||
                !out.temperature || !out.power || out.init() != NVML_SUCCESS)
                return NvmlApi{};
            out.ok = true;
            return out;
        }();
        return api;
    }

    nlohmann::json collect_gpu_info()
    {
        nlohmann::json out = nlohmann::json::array();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return out;
        }
        NvmlApi &nvml = nvml_api();
        for (int i = 0; i < count; ++i)
        {
            size_t free_bytes = 0, total_bytes = 0;
            cudaDeviceProp prop{};
            if (cudaSetDevice(i) != cudaSuccess ||
                cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
                cudaGetDeviceProperties(&prop, i) != cudaSuccess)
            {
                (void)cudaGetLastError();
                continue;
            }
            nlohmann::json gpu;
            gpu["id"] = i;
            gpu["name"] = prop.name;
            gpu["cc"] = std::to_string(prop.major) + "." + std::to_string(prop.minor);
            gpu["total_mb"] = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
            gpu["free_mb"] = static_cast<double>(free_bytes) / (1024.0 * 1024.0);
            gpu["used_mb"] = static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
            {
                char bus_id[32] = {};
                std::snprintf(bus_id, sizeof(bus_id), "%08x:%02x:%02x.0",
                              static_cast<unsigned>(prop.pciDomainID) & 0xffffffffu,
                              static_cast<unsigned>(prop.pciBusID),
                              static_cast<unsigned>(prop.pciDeviceID));
                gpu["pci_bus_id"] = bus_id;
            }
            if (nvml.ok)
            {
                nvmlDevice_t handle = nullptr;
                if (nvml.handle_by_index(static_cast<unsigned>(i), &handle) == NVML_SUCCESS &&
                    handle)
                {
                    nvmlUtilization_t util{};
                    if (nvml.utilization(handle, &util) == NVML_SUCCESS)
                    {
                        gpu["utilization_percent"] = util.gpu;
                        gpu["memory_utilization_percent"] = util.memory;
                    }
                    unsigned int temp = 0;
                    if (nvml.temperature(handle, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS)
                        gpu["temperature_c"] = temp;
                    unsigned int power_mw = 0;
                    if (nvml.power(handle, &power_mw) == NVML_SUCCESS)
                        gpu["power_w"] = static_cast<double>(power_mw) / 1000.0;
                    unsigned int power_limit_mw = 0;
                    if (nvml.power_limit &&
                        nvml.power_limit(handle, &power_limit_mw) == NVML_SUCCESS)
                        gpu["power_limit_w"] = static_cast<double>(power_limit_mw) / 1000.0;
                    unsigned int power_default_mw = 0;
                    if (nvml.power_default_limit &&
                        nvml.power_default_limit(handle, &power_default_mw) == NVML_SUCCESS)
                        gpu["power_default_w"] = static_cast<double>(power_default_mw) / 1000.0;
                    unsigned int power_min_mw = 0, power_max_mw = 0;
                    if (nvml.power_limit_constraints &&
                        nvml.power_limit_constraints(handle, &power_min_mw, &power_max_mw) ==
                            NVML_SUCCESS)
                    {
                        gpu["power_min_w"] = static_cast<double>(power_min_mw) / 1000.0;
                        gpu["power_max_w"] = static_cast<double>(power_max_mw) / 1000.0;
                    }
                    unsigned int clock_mhz = 0;
                    if (nvml.clock_info &&
                        nvml.clock_info(handle, NVML_CLOCK_GRAPHICS, &clock_mhz) == NVML_SUCCESS)
                        gpu["clock_mhz"] = clock_mhz;
                    unsigned int clock_max_mhz = 0;
                    if (nvml.max_clock_info &&
                        nvml.max_clock_info(handle, NVML_CLOCK_GRAPHICS, &clock_max_mhz) ==
                            NVML_SUCCESS)
                        gpu["clock_max_mhz"] = clock_max_mhz;
                    unsigned int fan_percent = 0;
                    if (nvml.fan_speed && nvml.fan_speed(handle, &fan_percent) == NVML_SUCCESS)
                        gpu["fan_percent"] = fan_percent;
                    unsigned int link_val = 0;
                    if (nvml.pcie_gen && nvml.pcie_gen(handle, &link_val) == NVML_SUCCESS)
                        gpu["pcie_gen"] = link_val;
                    if (nvml.pcie_width && nvml.pcie_width(handle, &link_val) == NVML_SUCCESS)
                        gpu["pcie_width"] = link_val;
                    if (nvml.max_pcie_gen &&
                        nvml.max_pcie_gen(handle, &link_val) == NVML_SUCCESS)
                        gpu["pcie_gen_max"] = link_val;
                    if (nvml.max_pcie_width &&
                        nvml.max_pcie_width(handle, &link_val) == NVML_SUCCESS)
                        gpu["pcie_width_max"] = link_val;
                }
            }
            out.push_back(std::move(gpu));
        }
        return out;
    }

    nlohmann::json collect_gpu_topology()
    {
        nlohmann::json out = {{"links", nlohmann::json::array()}};
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return out;
        }
        NvmlApi &nvml = nvml_api();
        if (!nvml.ok || count < 2)
            return out;
        std::vector<nvmlDevice_t> handles(static_cast<size_t>(count), nullptr);
        std::vector<std::string> bus_ids(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i)
        {
            cudaDeviceProp prop{};
            if (cudaSetDevice(i) != cudaSuccess || cudaGetDeviceProperties(&prop, i) != cudaSuccess)
            {
                (void)cudaGetLastError();
            }
            else
            {
                char bus_id[32] = {};
                std::snprintf(bus_id, sizeof(bus_id), "%08x:%02x:%02x.0",
                              static_cast<unsigned>(prop.pciDomainID) & 0xffffffffu,
                              static_cast<unsigned>(prop.pciBusID),
                              static_cast<unsigned>(prop.pciDeviceID));
                bus_ids[static_cast<size_t>(i)] = bus_id;
            }
            if (nvml.handle_by_index(static_cast<unsigned>(i), &handles[static_cast<size_t>(i)]) !=
                NVML_SUCCESS)
                handles[static_cast<size_t>(i)] = nullptr;
        }
        auto link_name = [](nvmlGpuTopologyLevel_t level) -> std::string
        {
            switch (level)
            {
            case NVML_TOPOLOGY_SINGLE:
                return "PIX";
            case NVML_TOPOLOGY_MULTIPLE:
                return "PXB";
            case NVML_TOPOLOGY_HOSTBRIDGE:
                return "PHB";
            case NVML_TOPOLOGY_NODE:
                return "NODE";
            case NVML_TOPOLOGY_SYSTEM:
                return "SYS";
            default:
                return "PCIE";
            }
        };
        for (int i = 0; i < count; ++i)
        {
            for (int j = i + 1; j < count; ++j)
            {
                if (!handles[static_cast<size_t>(i)] || !handles[static_cast<size_t>(j)])
                    continue;
                nlohmann::json link;
                link["a"] = i;
                link["b"] = j;
                int nvlinks = 0;
                if (nvml.nvlink_state && nvml.nvlink_remote_pci &&
                    !bus_ids[static_cast<size_t>(j)].empty())
                {
                    for (unsigned l = 0; l < NVML_NVLINK_MAX_LINKS; ++l)
                    {
                        nvmlEnableState_t state = NVML_FEATURE_DISABLED;
                        if (nvml.nvlink_state(handles[static_cast<size_t>(i)], l, &state) !=
                                NVML_SUCCESS ||
                            state != NVML_FEATURE_ENABLED)
                            continue;
                        nvmlPciInfo_t info{};
                        if (nvml.nvlink_remote_pci(handles[static_cast<size_t>(i)], l, &info) ==
                                NVML_SUCCESS &&
                            bus_ids[static_cast<size_t>(j)] == info.busId)
                            ++nvlinks;
                    }
                }
                if (nvlinks > 0)
                {
                    link["type"] = "NV" + std::to_string(nvlinks);
                    link["nvlink_count"] = nvlinks;
                }
                else if (nvml.topo_ancestor)
                {
                    nvmlGpuTopologyLevel_t level = NVML_TOPOLOGY_SYSTEM;
                    if (nvml.topo_ancestor(handles[static_cast<size_t>(i)],
                                           handles[static_cast<size_t>(j)],
                                           &level) == NVML_SUCCESS)
                        link["type"] = link_name(level);
                    else
                        link["type"] = "PCIE";
                }
                else
                {
                    link["type"] = "PCIE";
                }
                if (nvml.p2p_status)
                {
                    auto p2p_ok = [&](nvmlGpuP2PCapsIndex_t index) -> bool
                    {
                        nvmlGpuP2PStatus_t status = NVML_P2P_STATUS_UNKNOWN;
                        return nvml.p2p_status(handles[static_cast<size_t>(i)],
                                               handles[static_cast<size_t>(j)], index,
                                               &status) == NVML_SUCCESS &&
                               status == NVML_P2P_STATUS_OK;
                    };
                    const bool read = p2p_ok(NVML_P2P_CAPS_INDEX_READ);
                    const bool write = p2p_ok(NVML_P2P_CAPS_INDEX_WRITE);
                    const bool nvlink_p2p = p2p_ok(NVML_P2P_CAPS_INDEX_NVLINK);
                    link["p2p_read"] = read;
                    link["p2p_write"] = write;
                    link["p2p_nvlink"] = nvlink_p2p;
                    link["p2p"] = read && write;
                }
                out["links"].push_back(std::move(link));
            }
        }
        return out;
    }

    std::string nvml_error_text(const NvmlApi &nvml, nvmlReturn_t rc)
    {
        if (nvml.error_string)
        {
            const char *text = nvml.error_string(rc);
            if (text && text[0] != '\0')
                return text;
        }
        return "NVML error " + std::to_string(static_cast<int>(rc));
    }

    bool run_command_capture(const std::string &cmd, std::string &output)
    {
        output.clear();
        FILE *pipe = ::popen((cmd + " 2>&1").c_str(), "r");
        if (!pipe)
        {
            output = "failed to start command";
            return false;
        }
        char buf[256];
        while (std::fgets(buf, sizeof(buf), pipe))
            output += buf;
        const int status = ::pclose(pipe);
        const bool exited_ok = status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
        while (!output.empty() &&
               (output.back() == '\n' || output.back() == '\r' || output.back() == ' '))
            output.pop_back();
        return exited_ok;
    }

    bool smi_query_number(int gpu, const char *field, double &out)
    {
        std::ostringstream cmd;
        cmd << "nvidia-smi -i " << gpu << " --query-gpu=" << field
            << " --format=csv,noheader,nounits";
        std::string output;
        if (!run_command_capture(cmd.str(), output))
            return false;
        try
        {
            size_t used = 0;
            const double value = std::stod(output, &used);
            if (used == 0 || !std::isfinite(value))
                return false;
            out = value;
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    bool apply_gpu_control(int index, const lajilao::server::GpuControlRequest &req,
                           std::string &error)
    {
        NvmlApi &nvml = nvml_api();
        if (!nvml.ok)
        {
            error = "NVML is not available";
            return false;
        }
        nvmlDevice_t handle = nullptr;
        if (nvml.handle_by_index(static_cast<unsigned>(index), &handle) != NVML_SUCCESS ||
            !handle)
        {
            error = "GPU " + std::to_string(index) + ": handle unavailable";
            return false;
        }
        const std::string prefix = "GPU " + std::to_string(index) + ": ";

        if (req.power.present)
        {
            unsigned int limit_mw = 0;
            if (req.power.automatic)
            {
                if (!nvml.power_default_limit ||
                    nvml.power_default_limit(handle, &limit_mw) != NVML_SUCCESS)
                {
                    double default_w = 0.0;
                    if (!smi_query_number(index, "power.default_limit", default_w))
                    {
                        error = prefix + "cannot query default power limit";
                        return false;
                    }
                    limit_mw = static_cast<unsigned int>(
                        std::llround(default_w * 1000.0));
                }
            }
            else
            {
                limit_mw = static_cast<unsigned int>(
                    std::llround(req.power.value * 1000.0));
                unsigned int min_mw = 0, max_mw = 0;
                if (nvml.power_limit_constraints &&
                    nvml.power_limit_constraints(handle, &min_mw, &max_mw) == NVML_SUCCESS &&
                    (limit_mw < min_mw || limit_mw > max_mw))
                {
                    error = prefix + "power_limit_w out of range (" +
                            std::to_string(min_mw / 1000) + ".." +
                            std::to_string(max_mw / 1000) + " W)";
                    return false;
                }
            }
            const bool nvml_ok =
                nvml.set_power_limit && nvml.set_power_limit(handle, limit_mw) == NVML_SUCCESS;
            if (!nvml_ok)
            {
                std::ostringstream cmd;
                cmd << "nvidia-smi -i " << index << " -pl "
                    << static_cast<long long>(std::llround(static_cast<double>(limit_mw) / 1000.0));
                std::string output;
                if (!run_command_capture(cmd.str(), output))
                {
                    error = prefix + "set power limit failed: " +
                            (output.empty() ? "NVML/nvidia-smi error" : output);
                    return false;
                }
            }
        }

        if (req.clock.present)
        {
            if (req.clock.automatic)
            {
                const bool nvml_ok = nvml.reset_gpu_locked_clocks &&
                                     nvml.reset_gpu_locked_clocks(handle) == NVML_SUCCESS;
                if (!nvml_ok)
                {
                    std::ostringstream cmd;
                    cmd << "nvidia-smi -i " << index << " -rgc";
                    std::string output;
                    if (!run_command_capture(cmd.str(), output))
                    {
                        error = prefix + "reset clock failed: " +
                                (output.empty() ? "NVML/nvidia-smi error" : output);
                        return false;
                    }
                }
            }
            else
            {
                const unsigned int mhz = static_cast<unsigned int>(
                    std::llround(req.clock.value));
                const bool nvml_ok =
                    nvml.set_gpu_locked_clocks &&
                    nvml.set_gpu_locked_clocks(handle, mhz, mhz) == NVML_SUCCESS;
                if (!nvml_ok)
                {
                    std::ostringstream cmd;
                    cmd << "nvidia-smi -i " << index << " -lgc " << mhz << "," << mhz;
                    std::string output;
                    if (!run_command_capture(cmd.str(), output))
                    {
                        error = prefix + "set clock failed: " +
                                (output.empty() ? "NVML/nvidia-smi error" : output);
                        return false;
                    }
                }
            }
        }

        if (req.fan.present)
        {
            if (!nvml.set_fan_speed || (req.fan.automatic && !nvml.set_default_fan_speed))
            {
                error = prefix + "fan control not supported by NVML";
                return false;
            }
            unsigned int fan_count = 1;
            if (nvml.num_fans)
            {
                unsigned int reported = 0;
                if (nvml.num_fans(handle, &reported) == NVML_SUCCESS && reported > 0)
                    fan_count = reported;
            }
            const unsigned int speed = req.fan.automatic
                                           ? 0
                                           : static_cast<unsigned int>(
                                                 std::llround(req.fan.value));
            for (unsigned int fan = 0; fan < fan_count; ++fan)
            {
                const nvmlReturn_t rc =
                    req.fan.automatic ? nvml.set_default_fan_speed(handle, fan)
                                      : nvml.set_fan_speed(handle, fan, speed);
                if (rc != NVML_SUCCESS)
                {
                    error = prefix + "set fan failed: " + nvml_error_text(nvml, rc);
                    return false;
                }
            }
        }
        return true;
    }

    std::string query_param(const std::string &query, const std::string &key)
    {
        size_t pos = 0;
        while (pos <= query.size())
        {
            const size_t amp = query.find('&', pos);
            const std::string part = query.substr(pos, amp == std::string::npos ? std::string::npos
                                                                               : amp - pos);
            const size_t eq = part.find('=');
            if (eq != std::string::npos && part.substr(0, eq) == key)
                return part.substr(eq + 1);
            if (amp == std::string::npos)
                break;
            pos = amp + 1;
        }
        return {};
    }

    std::string trim_copy(const std::string &value)
    {
        size_t b = 0, e = value.size();
        while (b < e && std::isspace(static_cast<unsigned char>(value[b])))
            ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(value[e - 1])))
            --e;
        return value.substr(b, e - b);
    }

    void add_api_keys(std::vector<std::string> &keys, const std::string &raw)
    {
        std::string token;
        for (size_t i = 0; i <= raw.size(); ++i)
        {
            const char c = i < raw.size() ? raw[i] : ',';
            if (c == ',' || c == '\n' || c == '\r')
            {
                const std::string key = trim_copy(token);
                if (!key.empty() && std::find(keys.begin(), keys.end(), key) == keys.end())
                    keys.push_back(key);
                token.clear();
            }
            else
            {
                token.push_back(c);
            }
        }
    }

    bool constant_time_equal(const std::string &a, const std::string &b)
    {
        if (a.size() != b.size())
            return false;
        unsigned char diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff |= static_cast<unsigned char>(a[i] ^ b[i]);
        return diff == 0;
    }

    bool request_authorized(const lajilao::http::HttpRequest &req,
                            const std::vector<std::string> &keys)
    {
        if (keys.empty())
            return true;
        std::string token;
        const auto auth = req.headers.find("authorization");
        if (auth != req.headers.end())
        {
            const std::string value = trim_copy(auth->second);
            if (value.size() > 7 && value.compare(0, 7, "Bearer ") == 0)
                token = trim_copy(value.substr(7));
            else if (value.size() > 7 && value.compare(0, 7, "bearer ") == 0)
                token = trim_copy(value.substr(7));
        }
        if (token.empty())
        {
            const auto xkey = req.headers.find("x-api-key");
            if (xkey != req.headers.end())
                token = trim_copy(xkey->second);
        }
        if (token.empty())
            return false;
        for (const auto &key : keys)
            if (constant_time_equal(token, key))
                return true;
        return false;
    }

    bool is_loopback_host(const std::string &host)
    {
        return host == "127.0.0.1" || host == "localhost" || host == "::1";
    }

    void finish_disconnected(lajilao::server::InferenceService &service,
                             const std::shared_ptr<lajilao::server::GenerationHandle> &handle,
                             lajilao::server::MonitorStore &monitor,
                             const std::string &monitor_id)
    {
        service.cancel(handle);
        monitor.finish(monitor_id, 499, nullptr, "", "", "", "client disconnected");
    }

    bool handle_status_event(lajilao::server::MonitorStore &monitor,
                             const std::string &monitor_id,
                             const lajilao::server::GenerationEvent &ev)
    {
        using lajilao::server::GenerationEvent;
        if (ev.type == GenerationEvent::Type::Started)
        {
            monitor.mark_started(monitor_id);
            return true;
        }
        if (ev.type == GenerationEvent::Type::Phase)
        {
            monitor.set_phase(monitor_id, ev.phase, ev.prompt_tokens, ev.completion_tokens,
                              ev.prefill_done_tokens);
            return true;
        }
        if (ev.type == GenerationEvent::Type::PrefillProgress)
        {
            monitor.set_prefill_progress(monitor_id, ev.prefill_done_tokens,
                                         ev.prefill_total_tokens, ev.prefill_baseline);
            return true;
        }
        return false;
    }

    bool poll_event_or_disconnect(lajilao::http::ResponseWriter &w,
                                  lajilao::server::InferenceService &service,
                                  const std::shared_ptr<lajilao::server::GenerationHandle> &handle,
                                  lajilao::server::MonitorStore &monitor,
                                  const std::string &monitor_id,
                                  lajilao::server::GenerationEvent &ev, bool &disconnected)
    {
        disconnected = false;
        while (true)
        {
            if (w.peer_disconnected())
            {
                finish_disconnected(service, handle, monitor, monitor_id);
                disconnected = true;
                return false;
            }
            if (handle->try_pop_event(ev, 100))
                return true;
            if (handle->is_closed())
                return false;
        }
    }

    bool write_sse_checked(lajilao::http::ResponseWriter &w, const std::string &data,
                           lajilao::server::InferenceService &service,
                           const std::shared_ptr<lajilao::server::GenerationHandle> &handle,
                           lajilao::server::MonitorStore &monitor, const std::string &monitor_id)
    {
        if (w.write_sse(data))
            return true;
        finish_disconnected(service, handle, monitor, monitor_id);
        return false;
    }

    void handle_request(const lajilao::http::HttpRequest &req,
                        lajilao::http::ResponseWriter &w,
                        lajilao::server::InferenceService &service,
                        long long started_at,
                        lajilao::server::MonitorStore &monitor,
                        lajilao::server::SystemMonitor &sysmon,
                        const std::string &host, int port,
                        const std::vector<std::string> &api_keys)
    {
        using namespace lajilao::server;

        if (req.path == "/" || req.path == "/index.html")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            (void)w.send_content(200, "text/html; charset=utf-8",
                                 lajilao::server::web::index_html());
            return;
        }

        if (req.path == "/favicon.png" || req.path == "/logo.png" ||
            req.path == "/favicon.svg" || req.path == "/logo.svg")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const bool favicon = req.path.rfind("/favicon.", 0) == 0;
            const unsigned char *data = favicon ? lajilao::server::logo::favicon_png()
                                                : lajilao::server::logo::png();
            const std::size_t size = favicon ? lajilao::server::logo::favicon_png_size()
                                             : lajilao::server::logo::png_size();
            (void)w.send_content(
                200, "image/png",
                std::string(reinterpret_cast<const char *>(data), size));
            return;
        }

        const bool protected_path = req.path.rfind("/api/", 0) == 0 ||
                                    req.path.rfind("/v1/", 0) == 0 || req.path == "/v1";
        if (protected_path && !request_authorized(req, api_keys))
        {
            w.send_error(401, "invalid or missing API key");
            return;
        }

        if (req.path == "/api/status")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const ServiceStatus st = service.status();
            nlohmann::json models = nlohmann::json::array();
            for (const auto &spec : service.model_specs())
            {
                nlohmann::json m;
                m["id"] = spec.name;
                m["path"] = spec.path;
                m["gpus"] = spec.gpus;
                m["split"] = spec.split;
                m["context"] = spec.context;
                m["dflash"] = spec.dflash.empty() ? nlohmann::json(nullptr) : nlohmann::json(spec.dflash);
                m["backend"] = spec.backend;
                m["sampling"] = {{"temperature", spec.sampling.temperature},
                                 {"top_p", spec.sampling.top_p},
                                 {"top_k", spec.sampling.top_k}};
                m["duplex"] = spec.backend == "minicpm_o";
                m["audio"] = !spec.audio.empty();
                m["tts"] = !spec.tts.empty();
                m["token2wav"] = !spec.token2wav.empty();
                m["loaded"] = spec.name == st.loaded_model;
                models.push_back(std::move(m));
            }
            nlohmann::json out;
            out["status"] = st.loaded_model.empty() ? "degraded" : "ok";
            out["loaded_model"] = st.loaded_model.empty() ? nlohmann::json(nullptr)
                                                          : nlohmann::json(st.loaded_model);
            out["default_model"] = st.default_model;
            out["queued"] = st.queued;
            out["host"] = host;
            out["port"] = port;
            out["uptime_s"] = std::max(0LL, now_epoch_seconds() - started_at);
            out["models"] = std::move(models);
            const nlohmann::json mon = monitor.summary();
            out["monitor"] = mon;
            const auto &states = mon.contains("states") ? mon.at("states") : nlohmann::json::object();
            const uint64_t loading_count = states.value("loading", 0ULL);
            const uint64_t prefill_count = states.value("prefill", 0ULL);
            const uint64_t decode_count = states.value("decode", 0ULL);
            const uint64_t queued_count = states.value("queued", 0ULL);
            std::string engine_state = "idle";
            if (st.loaded_model.empty())
                engine_state = (st.queued > 0 || loading_count > 0) ? "loading" : "no_model";
            else if (st.queued > 0 || queued_count > 0)
                engine_state = "queued";
            else if (loading_count > 0)
                engine_state = "loading";
            else if (prefill_count > 0)
                engine_state = "prefill";
            else if (decode_count > 0)
                engine_state = "decode";
            out["engine_state"] = engine_state;
            out["state_counts"] = states;
            nlohmann::json inference = monitor.current_inference();
            if (!inference.value("active", false))
                inference["phase"] = engine_state;
            else if (engine_state == "loading" || engine_state == "queued")
                inference["phase"] = engine_state;
            out["inference"] = std::move(inference);
            out["system"] = sysmon.snapshot();
            out["gpus"] = collect_gpu_info();
            out["gpu_topology"] = collect_gpu_topology();
            w.send_json(200, out.dump());
            return;
        }

        if (req.path == "/api/gpu/control")
        {
            if (req.method != "POST")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            lajilao::server::GpuControlRequest control;
            std::string error;
            if (!lajilao::server::parse_gpu_control_request(req.body, control, error))
            {
                w.send_error(400, error);
                return;
            }
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess)
            {
                (void)cudaGetLastError();
                w.send_error(503, "CUDA device count unavailable");
                return;
            }
            std::vector<int> targets;
            if (control.all)
            {
                for (int i = 0; i < count; ++i)
                    targets.push_back(i);
            }
            else
            {
                if (control.gpu >= count)
                {
                    w.send_error(400, "gpu index out of range");
                    return;
                }
                targets.push_back(control.gpu);
            }
            nlohmann::json results = nlohmann::json::array();
            bool all_ok = true;
            std::string first_error;
            for (int index : targets)
            {
                std::string apply_error;
                const bool ok = apply_gpu_control(index, control, apply_error);
                nlohmann::json result;
                result["gpu"] = index;
                result["ok"] = ok;
                if (!ok)
                {
                    result["error"] = apply_error;
                    if (all_ok)
                        first_error = apply_error;
                    all_ok = false;
                }
                results.push_back(std::move(result));
            }
            nlohmann::json response;
            response["ok"] = all_ok;
            response["results"] = std::move(results);
            if (!all_ok)
                response["error"] = first_error;
            w.send_json(all_ok ? 200 : 500, response.dump());
            return;
        }

        if (req.path == "/api/requests")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const std::string id = query_param(req.query, "id");
            if (!id.empty())
            {
                const nlohmann::json record = monitor.get(id);
                if (record.is_null())
                {
                    w.send_error(404, "request not found");
                    return;
                }
                w.send_json(200, record.dump());
                return;
            }
            nlohmann::json out;
            out["requests"] = monitor.list_summary();
            out["summary"] = monitor.summary();
            w.send_json(200, out.dump());
            return;
        }

        if (req.path == "/health")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const ServiceStatus st = service.status();
            nlohmann::json health;
            health["status"] = st.loaded_model.empty() ? "degraded" : "ok";
            if (st.loaded_model.empty())
                health["loaded_model"] = nullptr;
            else
                health["loaded_model"] = st.loaded_model;
            health["default_model"] = st.default_model;
            health["queued"] = st.queued;
            w.send_json(200, health.dump());
            return;
        }

        if (req.path == "/v1/models")
        {
            if (req.method != "GET")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const ServiceStatus st = service.status();
            nlohmann::json data = nlohmann::json::array();
            for (const auto &spec : service.model_specs())
            {
                nlohmann::json item;
                item["id"] = spec.name;
                item["object"] = "model";
                item["created"] = started_at;
                item["owned_by"] = "lajilao";
                item["backend"] = spec.backend;
                item["sampling"] = {{"temperature", spec.sampling.temperature},
                                    {"top_p", spec.sampling.top_p},
                                    {"top_k", spec.sampling.top_k}};
                item["duplex"] = spec.backend == "minicpm_o";
                item["loaded"] = (spec.name == st.loaded_model);
                data.push_back(std::move(item));
            }
            nlohmann::json resp;
            resp["object"] = "list";
            resp["data"] = std::move(data);
            w.send_json(200, resp.dump());
            return;
        }

        if (req.path == "/v1/duplex/session")
        {
            if (req.method != "POST")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            std::string model_name = service.default_model();
            if (!req.body.empty())
            {
                try
                {
                    const auto body = nlohmann::json::parse(req.body);
                    if (!body.is_object())
                        throw std::invalid_argument("request body must be a JSON object");
                    if (body.contains("model"))
                    {
                        if (!body.at("model").is_string())
                            throw std::invalid_argument("model must be a string");
                        model_name = body.at("model").get<std::string>();
                    }
                }
                catch (const std::exception &e)
                {
                    w.send_error(400, e.what());
                    return;
                }
            }
            try
            {
                const std::string session_id = service.open_duplex_session(model_name);
                nlohmann::json resp;
                resp["session_id"] = session_id;
                resp["model"] = model_name;
                resp["backend"] = "minicpm_o";
                resp["sample_rate_in"] = 16000;
                resp["sample_rate_out"] = 24000;
                resp["unit_samples"] = 16000;
                resp["channels"] = 1;
                resp["format"] = "pcm16";
                w.send_json(200, resp.dump());
            }
            catch (const std::exception &e)
            {
                w.send_error(400, e.what());
            }
            return;
        }

        if (req.path == "/v1/duplex/close")
        {
            if (req.method != "POST")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const std::string session_id = query_param(req.query, "session_id");
            if (session_id.empty())
            {
                w.send_error(400, "session_id is required");
                return;
            }
            service.close_duplex_session(session_id);
            w.send_json(200, R"({"ok":true})");
            return;
        }

        if (req.path == "/v1/duplex/unit")
        {
            if (req.method != "POST")
            {
                w.send_error(405, "method not allowed");
                return;
            }
            const std::string session_id = query_param(req.query, "session_id");
            if (session_id.empty())
            {
                w.send_error(400, "session_id is required");
                return;
            }
            if (req.body.size() < 2 || (req.body.size() % 2) != 0 ||
                req.body.size() > 32000)
            {
                w.send_error(400,
                             "duplex unit body must be 1..16000 PCM16 samples (2..32000 bytes)");
                return;
            }
            float speak_threshold = 0.3f;
            int max_speak_tokens = 20;
            try
            {
                const std::string threshold_s =
                    query_param(req.query, "speak_threshold");
                if (!threshold_s.empty())
                    speak_threshold = std::stof(threshold_s);
                const std::string max_s =
                    query_param(req.query, "max_speak_tokens");
                if (!max_s.empty())
                    max_speak_tokens = std::stoi(max_s);
            }
            catch (const std::exception &)
            {
                w.send_error(400, "invalid speak_threshold or max_speak_tokens");
                return;
            }
            std::vector<int16_t> pcm(req.body.size() / 2);
            std::memcpy(pcm.data(), req.body.data(), req.body.size());
            std::shared_ptr<lajilao::server::DuplexHandle> handle;
            try
            {
                handle = service.submit_duplex_unit(session_id, std::move(pcm), speak_threshold,
                                                    max_speak_tokens);
            }
            catch (const lajilao::server::QueueFullError &e)
            {
                w.send_error(429, e.what());
                return;
            }
            catch (const std::exception &e)
            {
                w.send_error(400, e.what());
                return;
            }
            lajilao::server::DuplexUnitResult result;
            while (true)
            {
                if (w.peer_disconnected())
                {
                    handle->cancel();
                    return;
                }
                if (handle->wait(result, 100))
                    break;
            }
            if (!result.ok)
            {
                w.send_error(result.http_status,
                             lajilao::server::utf8_sanitize(result.error));
                return;
            }
            const auto &out = result.output;
            nlohmann::json resp;
            resp["unit_index"] = out.unit_index;
            resp["is_listen"] = out.is_listen;
            resp["end_of_turn"] = out.end_of_turn;
            resp["p_speak"] = out.p_speak;
            resp["text"] = lajilao::server::utf8_sanitize(out.text);
            resp["tokens"] = out.tokens;
            resp["audio_codes"] = out.audio_codes;
            resp["sample_rate"] = 24000;
            resp["pcm_samples"] = out.pcm24k.size();
            resp["pcm24k_base64"] =
                base64_encode(reinterpret_cast<const uint8_t *>(out.pcm24k.data()),
                              out.pcm24k.size() * sizeof(int16_t));
            w.send_json(200, resp.dump());
            return;
        }

        const bool is_completion = req.path == "/v1/completions";
        const bool is_chat = req.path == "/v1/chat/completions";
        if (!is_completion && !is_chat)
        {
            w.send_error(404, "not found");
            return;
        }
        if (req.method != "POST")
        {
            w.send_error(405, "method not allowed");
            return;
        }

        nlohmann::json body;
        try
        {
            body = nlohmann::json::parse(req.body);
        }
        catch (...)
        {
            w.send_error(400, "invalid JSON body");
            return;
        }
        if (!body.is_object())
        {
            w.send_error(400, "request body must be a JSON object");
            return;
        }

        GenerationParams params;
        std::string model_name = service.default_model();
        std::string prompt_text;
        try
        {
            params = parse_generation_params(body);
            if (body.contains("model"))
            {
                if (!body.at("model").is_string())
                    throw std::invalid_argument("model must be a string");
                model_name = body.at("model").get<std::string>();
            }
            if (const ModelSpec *spec = service.model_spec(model_name))
                apply_sampling_defaults(params, static_cast<float>(spec->sampling.temperature),
                                        static_cast<float>(spec->sampling.top_p),
                                        spec->sampling.top_k);
            if (is_chat)
            {
                const auto messages = parse_chat_messages(body);
                const auto tools = parse_tools(body);
                const int requested_strength = parse_reasoning_effort(body);
                const ChatTemplateCodec codec = service.chat_template_codec(model_name);
                params.tools = tools;
                if (codec == ChatTemplateCodec::Qwen4)
                {
                    const bool explicit_effort =
                        body.contains("reasoning_effort") &&
                        !body.at("reasoning_effort").is_null();
                    const int strength = explicit_effort ? requested_strength : 256;
                    params.include_reasoning = strength > 0;
                    prompt_text = render_qwen4_chat_prompt(messages, strength, tools);
                }
                else if (codec == ChatTemplateCodec::Cascade3)
                {
                    const bool explicit_effort =
                        body.contains("reasoning_effort") &&
                        !body.at("reasoning_effort").is_null();
                    const int strength = explicit_effort ? requested_strength : 256;
                    params.include_reasoning = strength > 0;
                    prompt_text = render_cascade3_chat_prompt(messages, strength, tools);
                }
                else
                {
                    const int strength = requested_strength;
                    params.include_reasoning = strength > 0;
                    // Merge the caller's leading system/developer message with the
                    // Muse system prompt and tool definitions, matching the GGUF
                    // chat template (one system block).
                    std::string instructions;
                    size_t first_message = 0;
                    if (!messages.empty() &&
                        (messages[0].role == "system" || messages[0].role == "developer"))
                    {
                        instructions = messages[0].content;
                        first_message = 1;
                    }
                    std::vector<ChatMessage> prompt_messages;
                    prompt_messages.reserve(messages.size() + 1);
                    ChatMessage system_msg;
                    system_msg.role = "system";
                    system_msg.content = muse_system_prompt(strength, tools, instructions);
                    prompt_messages.push_back(std::move(system_msg));
                    prompt_messages.insert(prompt_messages.end(),
                                           messages.begin() + static_cast<long>(first_message),
                                           messages.end());
                    prompt_text = render_chat_prompt(prompt_messages);
                }
            }
            else
            {
                if (!body.contains("prompt") || !body.at("prompt").is_string())
                    throw std::invalid_argument("prompt must be a string");
                prompt_text = body.at("prompt").get<std::string>();
                if (prompt_text.empty())
                    throw std::invalid_argument("prompt must not be empty");
            }
        }
        catch (const std::exception &e)
        {
            w.send_error(400, e.what());
            return;
        }

        const std::string monitor_id =
            monitor.begin("POST", req.path, model_name, params.stream, prompt_text, body.dump());

        std::shared_ptr<GenerationHandle> handle;
        try
        {
            handle = service.submit(model_name, std::move(prompt_text), is_chat, params);
        }
        catch (const QueueFullError &e)
        {
            monitor.finish(monitor_id, 429, nullptr, "", "", "", e.what());
            w.send_error(429, e.what());
            return;
        }
        catch (const std::exception &e)
        {
            monitor.finish(monitor_id, 400, nullptr, "", "", "", e.what());
            w.send_error(400, e.what());
            return;
        }

        const std::string id = make_id(is_chat ? "chatcmpl" : "cmpl");
        const long long created = now_epoch_seconds();
        bool include_usage = false;
        if (body.contains("stream_options") && body.at("stream_options").is_object())
        {
            const auto &stream_options = body.at("stream_options");
            if (stream_options.contains("include_usage") &&
                stream_options.at("include_usage").is_boolean())
            {
                include_usage = stream_options.at("include_usage").get<bool>();
            }
        }

        if (params.stream)
        {
            if (!w.start_sse())
            {
                finish_disconnected(service, handle, monitor, monitor_id);
                return;
            }
            if (is_chat)
            {
                const auto chunk = make_sse_chunk(true, id, created, model_name, "", "", true);
                if (!write_sse_checked(w, chunk.dump(), service, handle, monitor, monitor_id))
                    return;
            }
            GenerationEvent ev;
            GenerationOutput out;
            bool finished = false;
            while (true)
            {
                bool disconnected = false;
                if (!poll_event_or_disconnect(w, service, handle, monitor, monitor_id, ev,
                                              disconnected))
                {
                    if (disconnected)
                        return;
                    break;
                }
                if (handle_status_event(monitor, monitor_id, ev))
                    continue;
                if (ev.type == GenerationEvent::Type::Reasoning)
                {
                    monitor.append_reasoning(monitor_id, ev.data);
                    const auto chunk = make_sse_chunk(is_chat, id, created, model_name,
                                                      ev.data, "", false, true);
                    if (!write_sse_checked(w, chunk.dump(), service, handle, monitor,
                                           monitor_id))
                        return;
                    continue;
                }
                if (ev.type == GenerationEvent::Type::Delta)
                {
                    if (ev.data.empty())
                        continue;
                    monitor.mark_first_token(monitor_id);
                    monitor.append_output(monitor_id, ev.data);
                    const auto chunk = make_sse_chunk(is_chat, id, created, model_name,
                                                      ev.data, "", false);
                    if (!write_sse_checked(w, chunk.dump(), service, handle, monitor,
                                           monitor_id))
                        return;
                    continue;
                }
                if (ev.type == GenerationEvent::Type::Done)
                {
                    out = std::move(ev.output);
                    finished = true;
                    break;
                }
                const std::string msg = lajilao::server::utf8_sanitize(ev.data);
                monitor.finish(monitor_id, ev.http_status, nullptr, "", "", "", msg);
                nlohmann::json err;
                err["error"]["message"] = msg;
                err["error"]["type"] = "server_error";
                err["error"]["status"] = ev.http_status;
                (void)w.write_sse(err.dump());
                w.end_sse();
                return;
            }
            if (finished)
            {
                if (is_chat && !out.tool_calls.empty())
                {
                    const auto tool_chunk = make_sse_tool_calls_chunk(
                        id, created, model_name, out.tool_calls);
                    if (!write_sse_checked(w, tool_chunk.dump(), service, handle, monitor,
                                           monitor_id))
                        return;
                }
                auto final_chunk = make_sse_chunk(is_chat, id, created, model_name, "",
                                                  out.finish_reason, false);
                const auto usage = make_usage(static_cast<size_t>(out.prompt_tokens),
                                              out.completion_tokens, out.cached_tokens);
                if (include_usage)
                    final_chunk["usage"] = usage;
                const std::string final_body = final_chunk.dump();
                monitor.finish(monitor_id, 200, usage, out.finish_reason, out.text, final_body,
                               "");
                (void)w.write_sse(final_body);
            }
            else
            {
                monitor.finish(monitor_id, 500, nullptr, "", "", "",
                               "stream ended before completion");
            }
            w.end_sse();
            return;
        }

        GenerationEvent ev;
        GenerationOutput out;
        std::string error_message;
        int error_status = 500;
        bool error = false;
        while (true)
        {
            bool disconnected = false;
            if (!poll_event_or_disconnect(w, service, handle, monitor, monitor_id, ev,
                                          disconnected))
            {
                if (disconnected)
                    return;
                break;
            }
            if (handle_status_event(monitor, monitor_id, ev))
                continue;
            if (ev.type == GenerationEvent::Type::Done)
            {
                out = std::move(ev.output);
                break;
            }
            if (ev.type == GenerationEvent::Type::Error)
            {
                error_message = ev.data;
                error_status = ev.http_status;
                error = true;
                break;
            }
        }
        if (!error && out.finish_reason.empty() && out.text.empty() && out.completion_tokens == 0 &&
            out.prompt_tokens == 0)
        {
            error_message = "request cancelled";
            error_status = 499;
            error = true;
        }
        if (error)
        {
            error_message = lajilao::server::utf8_sanitize(error_message);
            monitor.finish(monitor_id, error_status, nullptr, "", "", "", error_message);
            w.send_error(error_status, error_message);
            return;
        }

        nlohmann::json choice;
        choice["index"] = 0;
        if (is_chat)
        {
            nlohmann::json message = {{"role", "assistant"}};
            if (out.text.empty() && !out.tool_calls.empty())
                message["content"] = nullptr;
            else
                message["content"] = out.text;
            if (!out.reasoning.empty())
            {
                message["reasoning_content"] = out.reasoning;
                monitor.append_reasoning(monitor_id, out.reasoning);
            }
            if (!out.tool_calls.empty())
            {
                nlohmann::json calls = nlohmann::json::array();
                for (const auto &tc : out.tool_calls)
                {
                    calls.push_back(
                        {{"id", lajilao::server::utf8_sanitize(tc.id)},
                         {"type", "function"},
                         {"function",
                          {{"name", lajilao::server::utf8_sanitize(tc.name)},
                           {"arguments", lajilao::server::utf8_sanitize(tc.arguments)}}}});
                }
                message["tool_calls"] = std::move(calls);
            }
            choice["message"] = std::move(message);
        }
        else
            choice["text"] = out.text;
        choice["finish_reason"] = out.finish_reason;

        nlohmann::json resp;
        resp["id"] = id;
        resp["object"] = is_chat ? "chat.completion" : "text_completion";
        resp["created"] = created;
        resp["model"] = model_name;
        resp["choices"] = nlohmann::json::array({std::move(choice)});
        resp["usage"] = make_usage(static_cast<size_t>(out.prompt_tokens),
                                   out.completion_tokens, out.cached_tokens);
        const std::string response_body = resp.dump();
        monitor.finish(monitor_id, 200, resp["usage"], out.finish_reason, out.text, response_body,
                       "");
        w.send_json(200, response_body);
    }

} // namespace

int main(int argc, char **argv)
{
    try
    {
        std::string host = "127.0.0.1";
        int port = 8080;
        std::string legacy_model_path;
        std::string models_path;
        std::string default_model_override;
        std::string gpus = "0,1";
        int split = -1;
        int context = 4096;
        std::string dflash_path = default_dflash_path();
        std::string backend = "qwen4";
        std::string ple_path = default_ple_path();
        std::string audio_path = env_value("LAJILAO_MINICPM_O_AUDIO");
        std::string audio_projector_path = env_value("LAJILAO_MINICPM_O_AUDIO_PROJECTOR");
        std::string tts_path = env_value("LAJILAO_MINICPM_O_TTS");
        std::string tts_projector_path = env_value("LAJILAO_MINICPM_O_TTS_PROJECTOR");
        std::string token2wav_dir = env_value("LAJILAO_MINICPM_O_TOKEN2WAV");
        std::string chat_template_codec = "auto";
        std::string api_key_arg;
        std::string api_key_file_arg;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto need = [&](const std::string &name) -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing value for " + name);
                return argv[++i];
            };
            if (arg == "--host")
                host = need(arg);
            else if (arg == "--port")
                port = std::stoi(need(arg));
            else if (arg == "--model")
                legacy_model_path = need(arg);
            else if (arg == "--backend")
                backend = need(arg);
            else if (arg == "--ple")
                ple_path = need(arg);
            else if (arg == "--audio")
                audio_path = need(arg);
            else if (arg == "--audio-projector")
                audio_projector_path = need(arg);
            else if (arg == "--tts")
                tts_path = need(arg);
            else if (arg == "--tts-projector")
                tts_projector_path = need(arg);
            else if (arg == "--token2wav")
                token2wav_dir = need(arg);
            else if (arg == "--chat-template-codec")
                chat_template_codec = need(arg);
            else if (arg == "--models")
                models_path = need(arg);
            else if (arg == "--default-model")
                default_model_override = need(arg);
            else if (arg == "--gpus")
                gpus = need(arg);
            else if (arg == "--split")
                split = std::stoi(need(arg));
            else if (arg == "--context")
                context = std::stoi(need(arg));
            else if (arg == "--dflash")
            {
                if (i + 1 < argc && argv[i + 1][0] != '-')
                    dflash_path = argv[++i];
                else
                    dflash_path = default_dflash_path();
            }
            else if (arg == "--dflash-path")
                dflash_path = need(arg);
            else if (arg == "--no-dflash")
                dflash_path.clear();
            else if (arg == "--api-key")
                api_key_arg = need(arg);
            else if (arg == "--api-key-file")
                api_key_file_arg = need(arg);
            else if (arg == "--help" || arg == "-h")
            {
                usage(argv[0]);
                return 0;
            }
            else
            {
                usage(argv[0]);
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (backend != "qwen4" && backend != "glimmer" && backend != "minicpm_o" &&
            backend != "cascade3")
            throw std::runtime_error(
                "--backend must be qwen4, glimmer, minicpm_o or cascade3");
        if (port < 0 || port > 65535)
            throw std::runtime_error("--port must be in [0, 65535]");
        if (context <= 0)
            throw std::runtime_error("--context must be positive");

        std::vector<std::string> api_keys;
        if (const char *env = std::getenv("LAJILAO_API_KEY"))
            add_api_keys(api_keys, env);
        if (const char *env = std::getenv("LAJILAO_API_KEYS"))
            add_api_keys(api_keys, env);
        std::string key_file = api_key_file_arg;
        if (key_file.empty())
            if (const char *env = std::getenv("LAJILAO_API_KEY_FILE"))
                key_file = env;
        if (!key_file.empty())
        {
            std::ifstream f(key_file);
            if (!f)
                throw std::runtime_error("cannot open API key file: " + key_file);
            std::string line;
            while (std::getline(f, line))
                add_api_keys(api_keys, line);
        }
        if (!api_key_arg.empty())
            add_api_keys(api_keys, api_key_arg);
        if (!is_loopback_host(host) && api_keys.empty())
            throw std::runtime_error(
                "binding non-loopback host requires --api-key, --api-key-file or LAJILAO_API_KEY");

        std::stringstream gs(gpus);
        std::string g;
        std::vector<int> devs;
        while (std::getline(gs, g, ','))
        {
            if (!g.empty())
                devs.push_back(std::stoi(g));
        }
        if (devs.empty() || devs.size() > 2)
            throw std::runtime_error("--gpus must be one or two device ids, e.g. 0 or 0,1");

        lajilao::server::ModelsConfig models_config;
        try
        {
            models_config = load_models_config(models_path, legacy_model_path,
                                               default_model_override, devs, split, context,
                                               dflash_path, backend, ple_path,
                                               chat_template_codec, audio_path,
                                               audio_projector_path, tts_path,
                                               tts_projector_path, token2wav_dir);
        }
        catch (const std::exception &)
        {
            usage(argv[0]);
            throw;
        }

        lajilao::server::InferenceService service(models_config);
        const long long started_at = now_epoch_seconds();
        lajilao::server::MonitorStore monitor;
        lajilao::server::SystemMonitor sysmon;
        int bound_port = port;
        lajilao::http::HttpServer server(
            host, static_cast<uint16_t>(port),
            [&](const lajilao::http::HttpRequest &req,
                lajilao::http::ResponseWriter &w)
            { handle_request(req, w, service, started_at, monitor, sysmon, host, bound_port,
                             api_keys); });
        server.start();
        bound_port = server.port();

        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        std::signal(SIGPIPE, SIG_IGN);

        const auto *default_spec = models_config.find(models_config.default_model);
        std::ostringstream default_gpus;
        if (default_spec)
        {
            for (size_t i = 0; i < default_spec->gpus.size(); ++i)
            {
                if (i)
                    default_gpus << ',';
                default_gpus << default_spec->gpus[i];
            }
        }
        std::cout << "lajilao-server listening on http://" << host << ':' << server.port()
                  << " (default_model=" << models_config.default_model
                  << ", models=" << models_config.models.size()
                  << ", default_gpus=" << default_gpus.str()
                  << ", default_split=" << (default_spec ? default_spec->split : -1)
                  << ", default_context=" << (default_spec ? default_spec->context : context)
                  << ", default_dflash="
                  << (default_spec && !default_spec->dflash.empty() ? default_spec->dflash
                                                                    : "disabled")
                  << ", auth=" << (api_keys.empty() ? "off" : "on") << ")\n"
                  << std::flush;
        while (!g_stop)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

        std::cout << "shutting down...\n" << std::flush;
        service.cancel_all();
        server.stop();
        service.stop();
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
