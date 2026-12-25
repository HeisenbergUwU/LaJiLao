#include "lajilao/core/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace
{
    bool file_exists(const char *path)
    {
        struct stat st{};
        return ::stat(path, &st) == 0 && S_ISREG(st.st_mode);
    }
}

int main(int argc, char **argv)
{
    std::string path;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)
            path = argv[++i];
    }
    if (path.empty())
    {
        if (const char *env = std::getenv("LAJILAO_GLIMMER_MODEL"))
            if (env[0] != '\0')
                path = env;
    }
    if (path.empty())
        path = "/root/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    if (!file_exists(path.c_str()))
    {
        std::cout << "SKIP tokenizer benchmark (model not found: " << path << ")\n";
        return 0;
    }

    const auto tok = lajilao::Tokenizer::from_gguf_file(path);
    const std::string sample =
        "The quick brown fox jumps over the lazy dog. "
        "In 2026, Lajilao runs Muse-Glimmer 1.5 on two RTX 2080 Ti GPUs. "
        "中文测试，你好！ I'm we're they'll DON'T 123456 😀\n";
    std::string text;
    const int repeats = 2000;
    for (int i = 0; i < repeats; ++i)
        text += sample;

    std::vector<int32_t> ids;
    const int iters = 12;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        ids = tok.encode(text, true);
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double bytes = static_cast<double>(text.size()) * iters;
    const double mb_s = bytes / sec / (1024.0 * 1024.0);
    const double ns_per_byte = sec * 1e9 / static_cast<double>(text.size() * iters);
    std::cout << "tokenizer_bench: input_bytes=" << text.size() << " iters=" << iters
              << " tokens=" << ids.size() << " seconds=" << sec << " MB/s=" << mb_s
              << " ns/byte=" << ns_per_byte << '\n';

    const int threads = 4;
    const int concurrent_iters = 4;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<size_t> token_counts(static_cast<size_t>(threads), 0);
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t)
    {
        workers.emplace_back([&, t]()
        {
            ++ready;
            while (!go.load())
                std::this_thread::yield();
            std::vector<int32_t> local;
            for (int i = 0; i < concurrent_iters; ++i)
                local = tok.encode(text, true);
            token_counts[static_cast<size_t>(t)] = local.size();
        });
    }
    while (ready.load() < threads)
        std::this_thread::yield();
    const auto c0 = std::chrono::steady_clock::now();
    go.store(true);
    for (auto &th : workers)
        th.join();
    const auto c1 = std::chrono::steady_clock::now();
    const double csec = std::chrono::duration<double>(c1 - c0).count();
    const double cbytes = static_cast<double>(text.size()) * concurrent_iters * threads;
    const double cmb_s = cbytes / csec / (1024.0 * 1024.0);
    std::cout << "tokenizer_bench_concurrent: threads=" << threads
              << " iters=" << concurrent_iters << " seconds=" << csec
              << " MB/s=" << cmb_s << " speedup=" << (cmb_s / mb_s)
              << " tokens=" << token_counts[0] << '\n';
    return 0;
}
