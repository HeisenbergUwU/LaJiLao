// Real-model smoke test for Cascade-3; SKIP without model env.
#include "lajilao/core/tokenizer.hpp"
#include "lajilao/models/cascade3/cascade3.hpp"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

int main()
{
    const char *model_path = std::getenv("LAJILAO_CASCADE3_MODEL");
    if (!model_path || model_path[0] == '\0')
    {
        std::printf("SKIP: LAJILAO_CASCADE3_MODEL not set\n");
        return 0;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
    {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    try
    {
        lajilao::Tokenizer tok = lajilao::Tokenizer::from_gguf_file(model_path);
        const std::vector<int32_t> prompt = tok.encode("The capital of France is", false);
        lajilao::models::cascade3::Options opt;
        opt.model_path = model_path;
        opt.verbose = false;
        opt.context = 128;
        lajilao::models::cascade3::Model model(opt);
        const std::vector<int32_t> a = model.generate(prompt, 8);
        const std::vector<int32_t> b = model.generate(prompt, 8);
        if (a != b)
        {
            std::printf("FAIL: non-deterministic greedy output\n");
            return 1;
        }
        const int reused = model.prepare_prefix(prompt);
        if (reused != static_cast<int>(prompt.size()) || model.last_argmax() != a[0])
        {
            std::printf("FAIL: prefix cache reuse (%d/%zu)\n", reused, prompt.size());
            return 1;
        }
        std::printf("output tokens:");
        for (int32_t t : a)
            std::printf(" %d", t);
        std::printf("\ntext: %s\n", tok.decode(a, false).c_str());
        bool valid = !a.empty();
        for (int32_t t : a)
            valid = valid && t >= 0 && t < model.vocab_size();
        if (!valid)
        {
            std::printf("FAIL: invalid tokens\n");
            return 1;
        }
        std::printf("PASS: Cascade-3 smoke test\n");
        return 0;
    }
    catch (const std::exception &e)
    {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
