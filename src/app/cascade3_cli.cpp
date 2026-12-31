// CLI for the NVIDIA Nemotron-Labs Cascade-3-30B-A3B sm_75 backend.
#include "lajilao/app/cli_backends.hpp"
#include "lajilao/core/tokenizer.hpp"
#include "lajilao/models/cascade3/cascade3.hpp"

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
            << "  --model PATH      Cascade-3 Q4_K_M GGUF (or LAJILAO_CASCADE3_MODEL)\n"
            << "  --gpus 0,1        devices (default 0,1)\n"
            << "  --split N         first N layers on gpu0 (default 26)\n"
            << "  --context N       KV/context capacity (default 4096)\n"
            << "  --tokens LIST     comma-separated prompt token ids\n"
            << "  --prompt TEXT     text prompt (uses GGUF tokenizer)\n"
            << "  --max-tokens N    generated tokens (default 16)\n"
            << "  --benchmark       report prefill/decode timing\n"
            << "  --pp              force layer-split pipeline instead of TP\n"
            << "  --quiet\n";
    }
} // namespace

int run_cascade3_cli(int argc, char **argv)
{
    try
    {
        lajilao::models::cascade3::Options opt;
        opt.model_path = env_path("LAJILAO_CASCADE3_MODEL");
        std::string tokens_arg;
        std::string prompt;
        std::string dump_logits_path;
        std::string dump_hidden_path;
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
            else if (a == "--dump-hidden")
                dump_hidden_path = next();
            else if (a == "--benchmark")
                benchmark = true;
            else if (a == "--pp")
                opt.tensor_parallel = false;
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
            throw std::runtime_error(
                "no model found: pass --model or set LAJILAO_CASCADE3_MODEL");

        std::vector<int32_t> prompt_ids;
        std::unique_ptr<lajilao::Tokenizer> tokenizer;
        if (!tokens_arg.empty())
            prompt_ids = parse_tokens(tokens_arg);
        else if (!prompt.empty())
        {
            tokenizer = std::make_unique<lajilao::Tokenizer>(
                lajilao::Tokenizer::from_gguf_file(opt.model_path));
            prompt_ids = tokenizer->encode(prompt, false);
        }
        else
        {
            usage(argv[0]);
            return 2;
        }
        if (prompt_ids.empty())
            throw std::runtime_error("empty prompt");

        lajilao::models::cascade3::Model model(opt);
        model.reset();
        const auto t0 = std::chrono::steady_clock::now();
        model.prefill(prompt_ids, true);
        const auto t1 = std::chrono::steady_clock::now();
        const double prefill_s = std::chrono::duration<double>(t1 - t0).count();

        if (benchmark)
        {
            int32_t next = model.last_argmax();
            int gen = 1;
            const auto t2 = std::chrono::steady_clock::now();
            while (gen < max_tokens)
            {
                next = model.forward_token(next, true);
                ++gen;
            }
            const auto t3 = std::chrono::steady_clock::now();
            const double dec_s = std::chrono::duration<double>(t3 - t2).count();
            std::printf(
                "prompt_tokens=%zu prefill=%.3fs (%.1f tok/s) decode_tokens=%d decode=%.3fs "
                "(%.1f tok/s)\n",
                prompt_ids.size(), prefill_s,
                prefill_s > 0 ? static_cast<double>(prompt_ids.size()) / prefill_s : 0.0, gen,
                dec_s, dec_s > 0 ? static_cast<double>(gen - 1) / dec_s : 0.0);
            return 0;
        }

        if (!dump_hidden_path.empty())
        {
            const std::vector<float> h = model.copy_last_hidden();
            FILE *f = std::fopen(dump_hidden_path.c_str(), "wb");
            if (!f)
                throw std::runtime_error("cannot open --dump-hidden path");
            std::fwrite(h.data(), sizeof(float), h.size(), f);
            std::fclose(f);
        }
        if (!dump_logits_path.empty())
        {
            const std::vector<float> logits = model.copy_last_logits();
            FILE *f = std::fopen(dump_logits_path.c_str(), "wb");
            if (!f)
                throw std::runtime_error("cannot open --dump-logits path");
            std::fwrite(logits.data(), sizeof(float), logits.size(), f);
            std::fclose(f);
        }
        int32_t token = model.last_argmax();
        std::vector<int32_t> generated;
        generated.reserve(static_cast<size_t>(max_tokens));
        for (int i = 0; i < max_tokens; ++i)
        {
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
