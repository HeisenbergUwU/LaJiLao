// CLI for the Qwen4-35B-A3B (qwen4exp) sm_75 backend.
// Dependency: qwen4_cli -> qwen4::Model + Tokenizer.from_gguf_file.
#include "lajilao/app/cli_backends.hpp"
#include "lajilao/models/qwen4/qwen4.hpp"
#include "lajilao/core/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    std::string env_path(const char *name)
    {
        if (const char *env = std::getenv(name))
            if (env[0] != '\0')
                return env;
        return {};
    }

    std::vector<int32_t> parse_tokens(const std::string &s)
    {
        std::vector<int32_t> out;
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ','))
        {
            if (item.empty())
                continue;
            size_t used = 0;
            const long v = std::stol(item, &used, 10);
            if (used != item.size() || v < 0)
                throw std::runtime_error("invalid token id: " + item);
            out.push_back(static_cast<int32_t>(v));
        }
        return out;
    }

    void usage(const char *argv0)
    {
        std::cerr
            << "Usage: " << argv0 << " [options]\n"
            << "  --model PATH      trunk40 GGUF (or LAJILAO_QWEN4_MODEL)\n"
            << "  --ple PATH        PLE shard GGUF (or LAJILAO_QWEN4_PLE)\n"
            << "  --gpus 0,1        devices (default 0,1)\n"
            << "  --split N         first N layers on gpu0, rest on gpu1 (default 20)\n"
            << "  --context N       KV/context capacity (default 4096)\n"
            << "  --tokens LIST     comma-separated prompt token ids\n"
            << "  --prompt TEXT     text prompt (uses GGUF tokenizer)\n"
            << "  --max-tokens N    generated tokens (default 16)\n"
            << "  --benchmark       report prefill/decode timing\n"
            << "  --mtp PATH        MTP sidecar directory (dense.bin/dense.txt/experts.*)\n"
            << "  --spec N          speculative draft depth (default 3)\n"
            << "  --no-lookup       disable suffix-lookup speculative drafting\n"
            << "  --no-ple-preload  do not touch the PLE table at load\n"
            << "  --quiet\n";
    }
}

int run_qwen4_cli(int argc, char **argv)
{
    try
    {
        lajilao::models::qwen4::Options opt;
        opt.model_path = env_path("LAJILAO_QWEN4_MODEL");
        opt.ple_path = env_path("LAJILAO_QWEN4_PLE");
        std::string tokens_arg;
        std::string prompt;
        std::string dump_logits_path;
        std::string dump_layers_path;
        bool debug_topk = false;
        int max_tokens = 16;
        bool benchmark = false;

        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            auto next = [&]() -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--model")
                opt.model_path = next();
            else if (a == "--ple")
                opt.ple_path = next();
            else if (a == "--gpus")
            {
                const std::string g = next();
                const auto comma = g.find(',');
                opt.device0 = std::stoi(g.substr(0, comma));
                if (comma != std::string::npos)
                {
                    opt.device1 = std::stoi(g.substr(comma + 1));
                    opt.num_gpus = 2;
                }
                else
                    opt.num_gpus = 1;
            }
            else if (a == "--split")
                opt.split_layer = std::stoi(next());
            else if (a == "--context")
                opt.context = std::stoi(next());
            else if (a == "--tokens")
                tokens_arg = next();
            else if (a == "--prompt")
                prompt = next();
            else if (a == "--max-tokens")
                max_tokens = std::stoi(next());
            else if (a == "--dump-logits")
                dump_logits_path = next();
            else if (a == "--dump-layers")
                dump_layers_path = next();
            else if (a == "--debug-topk")
                debug_topk = true;
            else if (a == "--benchmark")
                benchmark = true;
            else if (a == "--mtp")
                opt.mtp_path = next();
            else if (a == "--spec")
                opt.spec = std::stoi(next());
            else if (a == "--no-lookup")
                opt.lookup = false;
            else if (a == "--no-ple-preload")
                opt.preload_ple = false;
            else if (a == "--quiet")
                opt.verbose = false;
            else if (a == "--help" || a == "-h")
            {
                usage(argv[0]);
                return 0;
            }
            else
                throw std::runtime_error("unknown option: " + a);
        }

        if (opt.model_path.empty())
            throw std::runtime_error("no model found: pass --model or set LAJILAO_QWEN4_MODEL");
        if (opt.ple_path.empty())
            throw std::runtime_error("no PLE shard found: pass --ple or set LAJILAO_QWEN4_PLE");

        std::vector<int32_t> prompt_ids;
        std::unique_ptr<lajilao::Tokenizer> tokenizer;
        if (!tokens_arg.empty())
        {
            prompt_ids = parse_tokens(tokens_arg);
        }
        else if (!prompt.empty())
        {
            tokenizer = std::make_unique<lajilao::Tokenizer>(
                lajilao::Tokenizer::from_gguf_file(opt.model_path));
            prompt_ids = tokenizer->encode(prompt, true);
        }
        else
        {
            usage(argv[0]);
            return 2;
        }
        if (prompt_ids.empty())
            throw std::runtime_error("empty prompt");

        lajilao::models::qwen4::Model model(opt);

        if (benchmark)
        {
            if (!opt.mtp_path.empty() || opt.lookup)
            {
                lajilao::models::qwen4::SpecStats stats;
                double prefill_s = 0.0, dec_s = 0.0;
                std::vector<int32_t> out =
                    model.generate_spec(prompt_ids, max_tokens, &stats, &prefill_s, &dec_s);
                const int gen = static_cast<int>(out.size());
                const double decode_tps =
                    dec_s > 0 ? static_cast<double>(std::max(0, gen - 1)) / dec_s : 0.0;
                const double acc =
                    stats.tried > 0 ? static_cast<double>(stats.accepted) / stats.tried : 0.0;
                std::printf(
                    "prompt_tokens=%zu prefill=%.3fs (%.1f tok/s) decode_tokens=%d "
                    "decode=%.3fs (%.1f tok/s) mtp_rounds=%ld accepted=%ld tried=%ld "
                    "accept=%.3f\n",
                    prompt_ids.size(), prefill_s,
                    prefill_s > 0 ? static_cast<double>(prompt_ids.size()) / prefill_s : 0.0,
                    gen, dec_s, decode_tps, stats.rounds, stats.accepted, stats.tried, acc);
                return 0;
            }
            model.reset();
            const auto t0 = std::chrono::steady_clock::now();
            model.prefill(prompt_ids, true);
            const auto t1 = std::chrono::steady_clock::now();
            const double prefill_s = std::chrono::duration<double>(t1 - t0).count();

            std::vector<float> logits = model.copy_last_logits();
            int32_t next = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            int gen = 1;
            const auto t2 = std::chrono::steady_clock::now();
            while (gen < max_tokens)
            {
                next = model.forward_token(next, true);
                ++gen;
            }
            const auto t3 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(t3 - t2).count();
            const double decode_tps = dec_s > 0 ? static_cast<double>(gen - 1) / dec_s : 0.0;
            std::printf(
                "prompt_tokens=%zu prefill=%.3fs (%.1f tok/s) decode_tokens=%d decode=%.3fs "
                "(%.1f tok/s)\n",
                prompt_ids.size(), prefill_s,
                prefill_s > 0 ? static_cast<double>(prompt_ids.size()) / prefill_s : 0.0, gen,
                dec_s, decode_tps);
            return 0;
        }

        if (!dump_layers_path.empty())
            model.prefill_dump_layers(prompt_ids, dump_layers_path);
        if (!opt.mtp_path.empty() && dump_logits_path.empty() && dump_layers_path.empty() &&
            !debug_topk)
        {
            std::vector<int32_t> generated = model.generate_spec(prompt_ids, max_tokens);
            std::cout << "tokens:";
            for (int32_t t : generated)
                std::cout << ' ' << t;
            std::cout << '\n';
            if (tokenizer)
                std::cout << "text: " << tokenizer->decode(generated, false) << '\n';
            return 0;
        }
        model.reset();
        model.prefill(prompt_ids, true);
        std::vector<float> logits = model.copy_last_logits();
        if (!dump_logits_path.empty())
        {
            FILE *f = std::fopen(dump_logits_path.c_str(), "wb");
            if (!f)
                throw std::runtime_error("cannot open --dump-logits path");
            std::fwrite(logits.data(), sizeof(float), logits.size(), f);
            std::fclose(f);
        }
        int32_t token = static_cast<int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::vector<int32_t> generated;
        generated.reserve(static_cast<size_t>(max_tokens));
        for (int i = 0; i < max_tokens; ++i)
        {
            if (debug_topk)
            {
                std::vector<float> lg = model.copy_last_logits();
                int b0 = 0, b1 = 0;
                for (int j = 0; j < (int)lg.size(); ++j)
                {
                    if (j == b0 || lg[j] > lg[b0])
                        b0 = j;
                }
                for (int j = 0; j < (int)lg.size(); ++j)
                    if (j != b0 && (j == b1 || lg[j] > lg[b1]))
                        b1 = j;
                std::printf("step %d top: %d %.5f / %d %.5f (margin %.5f)\n", i, b0, lg[b0],
                            b1, lg[b1], lg[b0] - lg[b1]);
            }
            generated.push_back(token);
            if (i + 1 < max_tokens)
                token = model.forward_token(token, true);
        }
        std::cout << "tokens:";
        for (int32_t t : generated)
            std::cout << ' ' << t;
        std::cout << '\n';
        if (tokenizer)
            std::cout << "text: " << tokenizer->decode(generated, false) << '\n';
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
