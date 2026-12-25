#include "lajilao/models/glimmer_1_5/glimmer.hpp"
#include "lajilao/core/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace
{

    const char *kDefaultModelPath = "/root/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    const char *kDefaultDflashPath = "/root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf";

    std::string default_model_path()
    {
        if (const char *env = std::getenv("LAJILAO_GLIMMER_MODEL"))
            if (env[0] != '\0')
                return env;
        struct stat st{};
        if (::stat(kDefaultModelPath, &st) == 0 && S_ISREG(st.st_mode))
            return kDefaultModelPath;
        return {};
    }

    std::string default_dflash_path()
    {
        if (const char *env = std::getenv("LAJILAO_DFLASH_MODEL"))
            if (env[0] != '\0')
                return env;
        struct stat st{};
        if (::stat(kDefaultDflashPath, &st) == 0 && S_ISREG(st.st_mode))
            return kDefaultDflashPath;
        return {};
    }

    void usage(const char *argv0)
    {
        std::cerr << "Usage: " << argv0
                  << " [--model <model.gguf>] [--prompt <text> | --tokens <id,id,...>]\n"
                     "       [--gpus 0,1] [--split N] [--context N] [--max-tokens N]\n"
                     "       [--reasoning-effort low|medium|high|xhigh] [--cuda-graph]\n"
                     "       [--kv-int8]\n"
                     "       [--dflash [draft.gguf] | --dflash-path <draft.gguf>]\n"
                     "       [--dflash-device N]\n"
                     "  With no --prompt/--tokens, starts an interactive multi-turn chat session\n"
                     "  after loading model, tokenizer and KV cache.\n"
                     "  Interactive commands: /exit | /quit, /reset, /help\n";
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
            long v = std::stol(item, &used, 10);
            if (used != item.size() || v < 0 || v > 2147483647L)
                throw std::runtime_error("invalid token id: " + item);
            out.push_back(static_cast<int32_t>(v));
        }
        if (out.empty())
            throw std::runtime_error("--tokens must contain at least one token id");
        return out;
    }

    struct GenerationResult
    {
        std::vector<int32_t> tokens;
        double prefill_s = 0.0;
        double decode_s = 0.0;
    };

    int32_t reasoning_strength(const std::string &effort)
    {
        if (effort == "low")
            return 8;
        if (effort == "medium")
            return 32;
        if (effort == "high")
            return 256;
        if (effort == "xhigh")
            return 512;
        throw std::runtime_error("unknown --reasoning-effort: " + effort +
                                 " (expected low|medium|high|xhigh)");
    }

    std::string make_system_prompt(int32_t strength)
    {
        std::time_t now = std::time(nullptr);
        char date_buf[32] = "2026-01-01";
        if (const std::tm *tm = std::localtime(&now))
            std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%d", tm);
        std::ostringstream s;
        s << "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
          << "Knowledge cutoff: 2026-02-28.\n\n"
          << "Current date: " << date_buf << ".\n\n"
          << "Reasoning strength: " << strength << ".\n\n"
          << "Use the appropriate recipient for each message:\n\n"
          << "- \"self\": private reasoning and tool planning.\n"
          << "- \"commentary\": user-visible intermediate updates while the assistant will continue "
             "working, including messages sent to the user before or between tool calls.\n"
          << "- \"user\": messages that end the assistant turn, such as a completed response or "
             "clarification question that waits for the user's reply; do not use for pre-tool "
             "updates or partial responses.\n\n"
          << "# Valid recipients: \"self\", \"commentary\", \"user\".";
        return s.str();
    }

    std::string escape_user_text(const std::string &text)
    {
        std::string out;
        out.reserve(text.size());
        for (size_t i = 0; i < text.size(); ++i)
        {
            if (text[i] == '<' && i + 1 < text.size() && text[i + 1] == '|')
            {
                out += "< |";
                ++i;
            }
            else
            {
                out.push_back(text[i]);
            }
        }
        return out;
    }

    std::string render_assistant_text(const lajilao::Tokenizer &tokenizer,
                                      const std::vector<int32_t> &tokens)
    {
        const std::string raw = tokenizer.decode(tokens, false);
        const std::string marker = "to=user<|message|>";
        const size_t pos = raw.rfind(marker);
        if (pos != std::string::npos)
            return raw.substr(pos + marker.size());
        return tokenizer.decode(tokens, true);
    }

    GenerationResult generate(lajilao::models::glimmer_1_5::GlimmerModel &model,
                              const lajilao::Tokenizer &tokenizer,
                              const std::vector<int32_t> &prompt, int max_tokens)
    {
        if (prompt.empty())
            throw std::runtime_error("prompt is empty");
        model.reset_sequence();
        const auto prefill_t0 = std::chrono::steady_clock::now();
        int32_t next = model.prefill_batch(prompt.data(), static_cast<int>(prompt.size()));
        const auto prefill_t1 = std::chrono::steady_clock::now();

        GenerationResult res;
        res.tokens.reserve(static_cast<size_t>(std::max(0, max_tokens)));
        const auto decode_t0 = std::chrono::steady_clock::now();
        const int32_t eos = model.config().eos_id;
        const int32_t eot = tokenizer.eot_id();
        for (int i = 0; i < max_tokens; ++i)
        {
            if (next == eos || next == eot || next == tokenizer.eos_id())
                break;
            res.tokens.push_back(next);
            if (i + 1 < max_tokens)
                next = model.forward_token(next);
        }
        const auto decode_t1 = std::chrono::steady_clock::now();
        res.prefill_s = std::chrono::duration<double>(prefill_t1 - prefill_t0).count();
        res.decode_s = std::chrono::duration<double>(decode_t1 - decode_t0).count();
        return res;
    }

} // namespace

int main(int argc, char **argv)
{
    try
    {
        std::string model_path = default_model_path();
        std::string gpus = "0,1";
        std::string tokens_s;
        std::string prompt_text;
        bool has_prompt = false;
        int split = -1;
        int context = 4096;
        int max_tokens = 16;
        bool max_tokens_set = false;
        std::string reasoning_effort = "low";
        bool use_cuda_graph = false;
        bool kv_int8 = false;
        std::string dflash_path;
        int dflash_device = -1;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto need = [&](const std::string &name) -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing value for " + name);
                return argv[++i];
            };
            if (arg == "--model")
                model_path = need(arg);
            else if (arg == "--gpus")
                gpus = need(arg);
            else if (arg == "--tokens")
                tokens_s = need(arg);
            else if (arg == "--prompt")
            {
                prompt_text = need(arg);
                has_prompt = true;
            }
            else if (arg == "--split")
                split = std::stoi(need(arg));
            else if (arg == "--context")
                context = std::stoi(need(arg));
            else if (arg == "--max-tokens")
            {
                max_tokens = std::stoi(need(arg));
                max_tokens_set = true;
            }
            else if (arg == "--reasoning-effort")
                reasoning_effort = need(arg);
            else if (arg == "--cuda-graph")
                use_cuda_graph = true;
            else if (arg == "--kv-int8")
                kv_int8 = true;
            else if (arg == "--dflash")
            {
                if (i + 1 < argc && argv[i + 1][0] != '-')
                    dflash_path = argv[++i];
                else
                    dflash_path = default_dflash_path();
            }
            else if (arg == "--dflash-path")
                dflash_path = need(arg);
            else if (arg == "--dflash-device")
                dflash_device = std::stoi(need(arg));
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
        if (model_path.empty())
        {
            usage(argv[0]);
            throw std::runtime_error("no model found: pass --model or set LAJILAO_GLIMMER_MODEL");
        }
        if (has_prompt && !tokens_s.empty())
            throw std::runtime_error("pass at most one of --prompt or --tokens");
        const bool interactive = !has_prompt && tokens_s.empty();
        if (interactive && !dflash_path.empty())
            throw std::runtime_error(
                "--dflash is not supported in interactive chat mode; pass --prompt or --tokens");
        if (interactive && !max_tokens_set)
            max_tokens = 128;
        const int32_t strength = reasoning_strength(reasoning_effort);

        lajilao::models::glimmer_1_5::GlimmerOptions opts;
        opts.model_path = model_path;
        opts.split_layer = split;
        opts.max_context = context;
        opts.use_cuda_graph = use_cuda_graph;
        opts.kv_int8 = kv_int8;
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
        opts.num_gpus = static_cast<int>(devs.size());
        opts.device0 = devs[0];
        if (devs.size() == 2)
            opts.device1 = devs[1];

        const auto load_t0 = std::chrono::steady_clock::now();
        lajilao::models::glimmer_1_5::GlimmerModel model(opts);
        if (!dflash_path.empty())
            model.enable_dflash(dflash_path, dflash_device, model_path);
        const auto load_t1 = std::chrono::steady_clock::now();
        const auto &cfg = model.config();
        const auto &tokenizer = model.tokenizer();
        std::vector<int32_t> prompt;
        if (has_prompt)
            prompt = tokenizer.encode(prompt_text, true);
        else if (!tokens_s.empty())
            prompt = parse_tokens(tokens_s);
        std::cout << "loaded " << model_path << ": layers=" << cfg.n_layers
                  << " embd=" << cfg.n_embd << " ffn=" << cfg.n_ff
                  << " heads=" << cfg.n_head << " kv=" << cfg.n_kv
                  << " vocab=" << cfg.vocab_size << " context=" << opts.max_context
                  << " split=" << (opts.num_gpus == 2
                                       ? (split >= 0 ? split : cfg.n_layers / 2)
                                       : cfg.n_layers)
                  << " load_s="
                  << std::chrono::duration<double>(load_t1 - load_t0).count() << '\n';
        std::cout << "tokenizer: vocab=" << tokenizer.vocab_size()
                  << " bos=" << tokenizer.bos_id()
                  << " eos=" << tokenizer.eos_id()
                  << " eot=" << tokenizer.eot_id()
                  << " pad=" << tokenizer.pad_id() << '\n';
        const bool model_kv_int8 = model.kv_int8();
        const size_t kv_elems =
            static_cast<size_t>(opts.max_context) * static_cast<size_t>(cfg.n_kv) *
            static_cast<size_t>(cfg.head_dim) * 2u;
        const size_t kv_per_layer =
            model_kv_int8 ? kv_elems +
                                static_cast<size_t>(opts.max_context) *
                                    static_cast<size_t>(cfg.n_kv) * 2u * sizeof(float)
                          : kv_elems * sizeof(uint16_t);
        std::cout << "kv_cache: " << (model_kv_int8 ? "int8" : "fp16")
                  << " layers=" << cfg.n_layers
                  << " per_layer_kv=" << (kv_per_layer >> 10) << " KiB"
                  << " total_kv=" << ((kv_per_layer * static_cast<size_t>(cfg.n_layers)) >> 20)
                  << " MiB\n";
        if (model.dflash_enabled())
            std::cout << "dflash: loaded " << dflash_path
                      << " device=" << model.dflash_device()
                      << " vram_mib=" << (model.dflash_vram_bytes() / 1048576.0) << '\n';
        model.print_memory_usage(std::cout);

        if (interactive)
        {
            std::cout << "interactive mode (multi-turn chat, reasoning=" << reasoning_effort
                      << "): enter a prompt; /exit, /reset, /help\n";
            const std::string system_prompt = make_system_prompt(strength);
            bool first_turn = true;
            model.reset_sequence();
            std::string line;
            while (true)
            {
                std::cout << "> " << std::flush;
                if (!std::getline(std::cin, line))
                {
                    std::cout << '\n';
                    break;
                }
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty())
                    continue;
                if (line == "/exit" || line == "/quit")
                    break;
                if (line == "/help")
                {
                    std::cout << "/exit, /quit  exit\n/reset        clear KV cache context\n"
                                 "/help         show this help\n";
                    continue;
                }
                if (line == "/reset")
                {
                    model.reset_sequence();
                    first_turn = true;
                    std::cout << "KV context reset.\n";
                    continue;
                }
                try
                {
                    std::ostringstream turn;
                    if (first_turn)
                    {
                        turn << "<|begin_of_text|><|start|>system<|message|>" << system_prompt
                             << "<|eot|>";
                    }
                    turn << "<|start|>user<|message|>" << escape_user_text(line)
                         << "<|eot|><|start|>assistant";
                    const auto prefill_ids = tokenizer.encode(turn.str(), false);
                    if (model.position() + static_cast<int>(prefill_ids.size()) >=
                        opts.max_context)
                    {
                        throw std::runtime_error(
                            "context full (" + std::to_string(model.position() + prefill_ids.size()) +
                            "/" + std::to_string(opts.max_context) + "); use /reset or raise --context");
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    int32_t next =
                        model.prefill_batch(prefill_ids.data(), static_cast<int>(prefill_ids.size()));
                    const auto prefill_t1 = std::chrono::steady_clock::now();
                    std::vector<int32_t> generated;
                    generated.reserve(static_cast<size_t>(max_tokens));
                    const int32_t eot = tokenizer.eot_id();
                    const int32_t eos = tokenizer.eos_id();
                    const auto decode_t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < max_tokens; ++i)
                    {
                        if (next == eot || next == eos)
                            break;
                        generated.push_back(next);
                        next = model.forward_token(next);
                    }
                    const auto decode_t1 = std::chrono::steady_clock::now();
                    // Close the assistant turn in KV so the next turn can continue from it.
                    (void)model.forward_token(eot);
                    first_turn = false;

                    const double prefill_s =
                        std::chrono::duration<double>(prefill_t1 - t0).count();
                    const double decode_s =
                        std::chrono::duration<double>(decode_t1 - decode_t0).count();
                    std::cout << render_assistant_text(tokenizer, generated) << '\n';
                    const double decode_tps =
                        (decode_s > 0.0 && generated.size() > 1)
                            ? (generated.size() - 1) / decode_s
                            : 0.0;
                    std::cerr << "[ctx=" << model.position() << " prefill " << prefill_ids.size()
                              << " tok in " << prefill_s << " s, decode " << generated.size()
                              << " tok in " << decode_s << " s, " << decode_tps << " tok/s]\n";
                }
                catch (const std::exception &e)
                {
                    std::cerr << "error: " << e.what() << '\n';
                }
            }
            return 0;
        }

        GenerationResult result;
        if (model.dflash_enabled())
        {
            if (prompt.empty())
                throw std::runtime_error("prompt is empty");
            lajilao::models::glimmer_1_5::DFlash2Stats st;
            std::vector<int32_t> stops;
            if (tokenizer.eot_id() >= 0)
                stops.push_back(tokenizer.eot_id());
            if (tokenizer.eos_id() >= 0 && tokenizer.eos_id() != tokenizer.eot_id())
                stops.push_back(tokenizer.eos_id());
            const std::vector<int32_t> *stops_ptr = stops.empty() ? nullptr : &stops;
            result.tokens = model.generate_greedy_dflash2(prompt, max_tokens, &st, stops_ptr);
            result.prefill_s = st.prefill_s;
            result.decode_s = st.decode_s;
            const double acc_rate =
                st.drafted > 0 ? static_cast<double>(st.accepted) / st.drafted : 0.0;
            std::cout << "dflash_stats: blocks=" << st.blocks << " drafted=" << st.drafted
                      << " accepted=" << st.accepted << " corrections=" << st.corrections
                      << " accept_rate=" << (acc_rate * 100.0) << "% draft_ms_per_block="
                      << (st.blocks > 0 ? 1000.0 * st.draft_s / st.blocks : 0.0)
                      << " verify_ms_per_block="
                      << (st.blocks > 0 ? 1000.0 * st.verify_s / st.blocks : 0.0) << '\n';
        }
        else
        {
            result = generate(model, tokenizer, prompt, max_tokens);
        }
        const double prefill_s = result.prefill_s;
        const double decode_s = result.decode_s;
        std::cout << "prompt_tokens=" << prompt.size() << " generated_tokens=" << result.tokens.size()
                  << '\n';
        std::cout << "prefill_s=" << prefill_s << " prefill_tok_s="
                  << (prefill_s > 0.0 ? prompt.size() / prefill_s : 0.0) << '\n';
        std::cout << "decode_s=" << decode_s << " decode_tok_s="
                  << (decode_s > 0.0 && result.tokens.size() > 1
                          ? (result.tokens.size() - 1) / decode_s
                          : 0.0)
                  << '\n';
        std::cout << "prompt_ids:";
        for (int32_t id : prompt)
            std::cout << ' ' << id;
        std::cout << '\n';
        std::cout << "generated:";
        for (int32_t id : result.tokens)
            std::cout << ' ' << id;
        std::cout << '\n';
        std::cout << "generated_text: " << tokenizer.decode(result.tokens, true) << '\n';
        model.print_memory_usage(std::cout);
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
