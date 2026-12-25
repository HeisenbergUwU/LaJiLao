// 优化版 Glimmer 1.5 端到端正确性测试：贪心输出、批量 prefill、DFlash2。
// End-to-end correctness test for the optimized Glimmer 1.5: greedy output,
// batched prefill, and DFlash2 speculative decoding.
#include "lajilao/models/glimmer_1_5/glimmer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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
} // namespace

int main()
{
    using namespace lajilao::models::glimmer_1_5;
    try
    {
        if (!file_exists(model_path()))
        {
            std::cout << "SKIP: model file not found: " << model_path() << "\n";
            return 0;
        }
        GlimmerOptions opts;
        opts.model_path = model_path();
        opts.num_gpus = 2;
        opts.device0 = 0;
        opts.device1 = 1;
        opts.max_context = 4096;
        GlimmerModel model(opts);
        model.print_memory_usage(std::cout);

        const std::vector<int32_t> prompt = {200000, 954, 7963, 323, 11698, 373};
        const std::vector<int32_t> expected = {
            13796, 26, 589, 7963, 323, 11698, 373, 13796,
            26, 589, 7963, 323, 11698, 373, 13796, 26};

        model.reset_sequence();
        int32_t next = 0;
        for (int32_t t : prompt)
            next = model.forward_token(t);
        std::vector<int32_t> out;
        out.reserve(16);
        for (int i = 0; i < 16; ++i)
        {
            out.push_back(next);
            if (i + 1 < 16)
                next = model.forward_token(next);
        }
        for (size_t i = 0; i < expected.size(); ++i)
            CHECK(out[i] == expected[i]);

        // Batch prefill should produce the same first generated token.
        model.reset_sequence();
        const int32_t first = model.prefill_batch(prompt.data(), static_cast<int>(prompt.size()));
        CHECK(first == expected[0]);

        // Batch prefill can also return the softcapped last-row logits for sampling.
        model.reset_sequence();
        std::vector<float> prefill_logits;
        const int32_t first_with_logits =
            model.prefill_batch(prompt.data(), static_cast<int>(prompt.size()), &prefill_logits);
        CHECK(first_with_logits == expected[0]);
        CHECK(prefill_logits.size() == static_cast<size_t>(model.config().vocab_size));
        int32_t argmax = 0;
        for (size_t i = 1; i < prefill_logits.size(); ++i)
            if (prefill_logits[i] > prefill_logits[static_cast<size_t>(argmax)])
                argmax = static_cast<int32_t>(i);
        CHECK(argmax == expected[0]);

        // Long-context split-KV attention must match the non-split path.
        {
            std::vector<int32_t> long_prompt(300);
            for (int i = 0; i < 300; ++i)
                long_prompt[static_cast<size_t>(i)] =
                    static_cast<int32_t>(1000 + (static_cast<int64_t>(i) * 7919 + 12345) %
                                                   (model.config().vocab_size - 2000));
            const int32_t probe = long_prompt[0];
            model.reset_sequence();
            model.prefill_batch(long_prompt.data(), 300);
            std::vector<float> split_logits;
            const int32_t split_next = model.forward_token(probe, &split_logits);

            setenv("LAJILAO_DISABLE_SPLIT_KV", "1", 1);
            model.reset_sequence();
            model.prefill_batch(long_prompt.data(), 300);
            std::vector<float> plain_logits;
            const int32_t plain_next = model.forward_token(probe, &plain_logits);
            unsetenv("LAJILAO_DISABLE_SPLIT_KV");
            CHECK(split_next == plain_next);
            CHECK(split_logits.size() == plain_logits.size());
            float max_diff = 0.0f;
            for (size_t i = 0; i < split_logits.size() && i < plain_logits.size(); ++i)
                max_diff = std::max(max_diff, std::fabs(split_logits[i] - plain_logits[i]));
            CHECK(max_diff < 0.5f);
        }

        // Prefix KV cache: extending a cached prompt must match a cold prefill.
        {
            std::vector<int32_t> base(40);
            for (int i = 0; i < 40; ++i)
                base[static_cast<size_t>(i)] =
                    static_cast<int32_t>(1000 + (static_cast<int64_t>(i) * 7919 + 12345) %
                                                   (model.config().vocab_size - 2000));
            std::vector<int32_t> ext = base;
            ext.push_back(373);
            ext.push_back(11698);
            ext.push_back(323);

            model.reset_sequence();
            model.prefill_batch(base.data(), static_cast<int>(base.size()));
            const int prefix = model.reusable_prefix_length(ext);
            CHECK(prefix == static_cast<int>(base.size()));
            model.set_position(prefix);
            std::vector<float> reused_logits;
            const int32_t reused_next =
                model.prefill_batch(ext.data() + prefix,
                                    static_cast<int>(ext.size()) - prefix, &reused_logits);

            model.reset_sequence();
            std::vector<float> fresh_logits;
            const int32_t fresh_next =
                model.prefill_batch(ext.data(), static_cast<int>(ext.size()), &fresh_logits);
            CHECK(reused_next == fresh_next);
            CHECK(reused_logits.size() == fresh_logits.size());
            float max_diff = 0.0f;
            for (size_t i = 0; i < reused_logits.size() && i < fresh_logits.size(); ++i)
                max_diff = std::max(max_diff, std::fabs(reused_logits[i] - fresh_logits[i]));
            CHECK(max_diff < 0.5f);

            // A prompt with a different first token cannot reuse any prefix.
            std::vector<int32_t> other = ext;
            other[0] = base[0] + 1;
            model.reset_sequence();
            model.prefill_batch(ext.data(), static_cast<int>(ext.size()));
            CHECK(model.reusable_prefix_length(other) == 0);
        }

        // DFlash2 greedy speculative decode on the same prompt.
        if (file_exists(draft_path()))
        {
            DFlash2Stats stats;
            model.reset_sequence();
            model.enable_dflash(draft_path());
            CHECK(model.dflash_device() == 0 || model.dflash_device() == 1);
            // On a clean machine this is device 0 (balanced TP drafter placement);
            // it may fall back to device 1 if another process fills GPU0.
            const auto df = model.generate_greedy_dflash2(prompt, 16, &stats, nullptr);
            CHECK(df.size() == expected.size());
            for (size_t i = 0; i < std::min(df.size(), expected.size()); ++i)
                CHECK(df[i] == expected[i]);

            // Streaming callback must observe each emitted token in order.
            std::vector<int32_t> streamed;
            auto on_token = [&](int32_t token) -> bool
            {
                streamed.push_back(token);
                return true;
            };
            const auto df_stream = model.generate_greedy_dflash2(
                prompt, 16, nullptr, nullptr, on_token);
            CHECK(df_stream == df);
            CHECK(streamed == df);

            // Returning false from the callback stops generation after that token.
            std::vector<int32_t> limited;
            auto stop_after_three = [&](int32_t token) -> bool
            {
                limited.push_back(token);
                return limited.size() < 3;
            };
            const auto df_limited = model.generate_greedy_dflash2(
                prompt, 16, nullptr, nullptr, stop_after_three);
            CHECK(df_limited.size() == 3);
            CHECK(limited.size() == 3);
            for (size_t i = 0; i < 3 && i < df.size(); ++i)
                CHECK(limited[i] == df[i]);

            // Prefix KV cache reuse with DFlash2: warm prefix state must
            // produce identical tokens to a cold run with reuse disabled.
            {
                std::vector<int32_t> ext = prompt;
                ext.push_back(323);
                ext.push_back(11698);
                ext.push_back(373);
                DFlash2Stats cold_stats;
                model.reset_sequence();
                const auto cold = model.generate_greedy_dflash2(ext, 8, &cold_stats, nullptr);

                model.reset_sequence();
                DFlash2Stats seed_stats;
                (void)model.generate_greedy_dflash2(prompt, 4, &seed_stats, nullptr);
                const int hint = model.reusable_prefix_length(ext);
                CHECK(hint >= static_cast<int>(prompt.size()));
                DFlash2Stats warm_stats;
                const auto warm =
                    model.generate_greedy_dflash2(ext, 8, &warm_stats, nullptr, {}, hint);
                CHECK(warm_stats.prefix_reused > 0);
                CHECK(warm == cold);
            }

            model.disable_dflash();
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
