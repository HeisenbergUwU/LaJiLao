// Qwen4-35B-A3B end-to-end regression (sm_75, 2 GPUs).
// Loads the local trunk40 GGUF + PLE shard when present and checks the first
// generated tokens against the reference greedy prefix (near-tie divergent
// tokens beyond this prefix depend on quantization/accumulation order).
#include "lajilao/models/qwen4/qwen4.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <vector>

static bool exists(const char *p)
{
    struct stat st{};
    return ::stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

int main()
{
    const char *env_model = std::getenv("LAJILAO_QWEN4_MODEL");
    const char *env_ple = std::getenv("LAJILAO_QWEN4_PLE");
    const char *model = (env_model && env_model[0]) ? env_model : "";
    const char *ple = (env_ple && env_ple[0]) ? env_ple : "";
    if (model[0] == '\0' || ple[0] == '\0' || !exists(model) || !exists(ple))
    {
        std::cout << "Qwen4 test: model files absent, SKIP\n";
        return 0;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2)
    {
        std::cout << "Qwen4 test: fewer than 2 GPUs, SKIP\n";
        return 0;
    }
    lajilao::models::qwen4::Options opt;
    opt.model_path = model;
    opt.ple_path = ple;
    opt.device0 = 0;
    opt.device1 = 1;
    opt.num_gpus = 2;
    opt.tensor_parallel = true;
    opt.context = 2300;
    opt.preload_ple = false;
    opt.verbose = false;
    try
    {
        lajilao::models::qwen4::Model m(opt);
        const std::vector<int32_t> prompt = {760, 6511, 314, 9338, 369};
        const auto a = m.generate(prompt, 16);
        const auto b = m.generate(prompt, 16);
        // Strata reference's stable greedy prefix (near-tie tokens beyond this depend on
        // accumulation/quantization order); repeated runs must be exactly identical.
        const std::vector<int32_t> prefix = {11751, 13, 561, 6511, 314};
        bool ok = (a == b) && a.size() >= prefix.size() &&
                  std::equal(prefix.begin(), prefix.end(), a.begin());
        if (!ok)
        {
            std::cerr << "Qwen4 test: greedy mismatch or nondeterminism\n  a:";
            for (int32_t t : a)
                std::cerr << ' ' << t;
            std::cerr << "\n  b:";
            for (int32_t t : b)
                std::cerr << ' ' << t;
            std::cerr << "\n  prefix:";
            for (int32_t t : prefix)
                std::cerr << ' ' << t;
            std::cerr << '\n';
            return 1;
        }
        // Prefix-cache regression: full prompt reuse and partial prefix reuse
        // including a long-context (>2048) QSA/indexer checkpoint.
        {
            const std::vector<int32_t> p1 = {760, 6511, 314, 9338, 369, 314};
            m.reset();
            m.prefill(p1, true);
            const int32_t p1_arg = m.last_argmax();
            const auto p1_logits = m.copy_last_logits();
            if (m.prepare_prefix(p1) != static_cast<int>(p1.size()) ||
                m.last_argmax() != p1_arg)
            {
                std::cerr << "Qwen4 test: full prefix reuse failed\n";
                return 1;
            }
            const auto reused_logits = m.copy_last_logits();
            if (reused_logits.size() != p1_logits.size() ||
                std::abs(reused_logits[0] - p1_logits[0]) > 1e-4f)
            {
                std::cerr << "Qwen4 test: restored logits mismatch\n";
                return 1;
            }
            std::vector<int32_t> p2 = p1;
            p2.push_back(9338);
            p2.push_back(369);
            const int reused = m.prepare_prefix(p2);
            if (reused != static_cast<int>(p1.size()))
            {
                std::cerr << "Qwen4 test: partial prefix reuse got " << reused << " expected "
                          << p1.size() << "\n";
                return 1;
            }
            std::vector<int32_t> suffix(p2.begin() + reused, p2.end());
            m.prefill(suffix, true);
            const int32_t pref_arg = m.last_argmax();
            m.reset();
            m.prefill(p2, true);
            if (pref_arg != m.last_argmax())
            {
                std::cerr << "Qwen4 test: short partial prefix mismatch\n";
                return 1;
            }

            const std::vector<int32_t> base = {760, 6511, 314, 9338, 369};
            std::vector<int32_t> long_p;
            long_p.reserve(2200);
            for (size_t i = 0; i < 2200; ++i)
                long_p.push_back(base[i % base.size()]);
            m.reset();
            m.prefill(long_p, true);
            std::vector<int32_t> long_q = long_p;
            long_q[2102] = (long_q[2102] + 17) % m.vocab_size();
            const int long_reused = m.prepare_prefix(long_q);
            if (long_reused != 2102)
            {
                std::cerr << "Qwen4 test: long prefix reuse got " << long_reused
                          << " expected 2102\n";
                return 1;
            }
            std::vector<int32_t> long_suffix(long_q.begin() + long_reused, long_q.end());
            m.prefill(long_suffix, true);
            const int32_t long_pref_arg = m.last_argmax();
            m.reset();
            m.prefill(long_q, true);
            const int32_t long_full_arg = m.last_argmax();
            if (long_pref_arg != long_full_arg)
            {
                std::cerr << "Qwen4 test: long partial prefix mismatch (" << long_pref_arg
                          << " vs " << long_full_arg << ")\n";
                return 1;
            }
        }
        std::cout << "Qwen4 test: PASS (first 16:";
        for (int32_t t : a)
            std::cout << ' ' << t;
        std::cout << ")\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Qwen4 test: failed: " << e.what() << '\n';
        return 1;
    }
}
