// End-to-end INT8 KV cache test: greedy tokens and prefill logits must match
// the default FP16 path; DFlash2 target verification also exercises INT8 KV.
#include "lajilao/models/glimmer_1_5/glimmer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace
{
    int g_checks = 0;
    int g_failures = 0;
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

    const char *model_path()
    {
        if (const char *e = std::getenv("LAJILAO_GLIMMER_MODEL"))
            if (e[0] != '\0')
                return e;
        return "/root/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    }

    const char *draft_path()
    {
        if (const char *e = std::getenv("LAJILAO_DFLASH_MODEL"))
            if (e[0] != '\0')
                return e;
        return "/root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf";
    }

    bool file_exists(const char *p)
    {
        std::ifstream f(p, std::ios::binary);
        return f.good();
    }

    struct RunResult
    {
        std::vector<int32_t> tokens;
        std::vector<float> prefill_logits;
    };

    RunResult run_model(const char *path, bool kv_int8)
    {
        using namespace lajilao::models::glimmer_1_5;
        GlimmerOptions opts;
        opts.model_path = path;
        opts.num_gpus = 2;
        opts.device0 = 0;
        opts.device1 = 1;
        opts.max_context = 4096;
        opts.kv_int8 = kv_int8;
        GlimmerModel model(opts);
        const std::vector<int32_t> prompt = {200000, 954, 7963, 323, 11698, 373};
        RunResult out;
        model.reset_sequence();
        int32_t next = model.prefill_batch(prompt.data(), static_cast<int>(prompt.size()),
                                           &out.prefill_logits);
        out.tokens.reserve(16);
        for (int i = 0; i < 16; ++i)
        {
            out.tokens.push_back(next);
            if (i + 1 < 16)
                next = model.forward_token(next);
        }
        return out;
    }
} // namespace

int main()
{
    using namespace lajilao::models::glimmer_1_5;
    if (!file_exists(model_path()))
    {
        std::cout << "SKIP: model file not found: " << model_path() << "\n";
        return 0;
    }
    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count < 2)
    {
        std::cout << "SKIP: requires 2 CUDA devices\n";
        return 0;
    }
    try
    {
        RunResult fp16 = run_model(model_path(), false);
        RunResult int8 = run_model(model_path(), true);
        CHECK(fp16.tokens.size() == int8.tokens.size());
        for (size_t i = 0; i < std::min(fp16.tokens.size(), int8.tokens.size()); ++i)
            CHECK(fp16.tokens[i] == int8.tokens[i]);
        CHECK(fp16.prefill_logits.size() == int8.prefill_logits.size());
        float max_logit_diff = 0.0f;
        for (size_t i = 0;
             i < std::min(fp16.prefill_logits.size(), int8.prefill_logits.size()); ++i)
            max_logit_diff =
                std::max(max_logit_diff,
                         std::fabs(fp16.prefill_logits[i] - int8.prefill_logits[i]));
        std::cout << "int8 vs fp16 prefill logits max_abs_diff=" << max_logit_diff << "\n";
        CHECK(max_logit_diff < 1.0f);

        // CUDA Graph + layer-pipeline path uses the _dyn INT8 write/attention kernels.
        {
            auto run_pp = [](const char *path, bool use_cuda_graph)
            {
                GlimmerOptions opts;
                opts.model_path = path;
                opts.num_gpus = 2;
                opts.device0 = 0;
                opts.device1 = 1;
                opts.max_context = 4096;
                opts.tensor_parallel = false;
                opts.use_cuda_graph = use_cuda_graph;
                opts.kv_int8 = true;
                GlimmerModel model(opts);
                const std::vector<int32_t> prompt = {200000, 954, 7963, 323, 11698, 373};
                model.reset_sequence();
                int32_t next =
                    model.prefill_batch(prompt.data(), static_cast<int>(prompt.size()));
                std::vector<int32_t> tokens;
                tokens.reserve(16);
                for (int i = 0; i < 16; ++i)
                {
                    tokens.push_back(next);
                    if (i + 1 < 16)
                        next = model.forward_token(next);
                }
                return tokens;
            };
            const auto pp_eager = run_pp(model_path(), false);
            const auto pp_graph = run_pp(model_path(), true);
            CHECK(pp_graph == pp_eager);
        }

        if (file_exists(draft_path()))
        {
            GlimmerOptions opts;
            opts.model_path = model_path();
            opts.num_gpus = 2;
            opts.device0 = 0;
            opts.device1 = 1;
            opts.max_context = 4096;
            opts.kv_int8 = true;
            GlimmerModel model(opts);
            model.reset_sequence();
            model.enable_dflash(draft_path());
            DFlash2Stats stats;
            const auto df = model.generate_greedy_dflash2(
                {200000, 954, 7963, 323, 11698, 373}, 16, &stats, nullptr);
            CHECK(df.size() == int8.tokens.size());
            for (size_t i = 0; i < std::min(df.size(), int8.tokens.size()); ++i)
                CHECK(df[i] == int8.tokens[i]);
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "unexpected exception: " << e.what() << '\n';
        ++g_failures;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAILED") << " (" << g_checks << " checks, "
              << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
