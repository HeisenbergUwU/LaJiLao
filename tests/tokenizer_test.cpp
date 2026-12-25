#include "lajilao/core/tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace
{

    int g_failures = 0;
    int g_checks = 0;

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

    void check_ids(const char *what, const std::vector<int32_t> &got,
                   const std::vector<int32_t> &expected)
    {
        ++g_checks;
        if (got != expected)
        {
            ++g_failures;
            std::cerr << "FAIL " << what << ": got [";
            for (size_t i = 0; i < got.size(); ++i)
                std::cerr << (i ? "," : "") << got[i];
            std::cerr << "] expected [";
            for (size_t i = 0; i < expected.size(); ++i)
                std::cerr << (i ? "," : "") << expected[i];
            std::cerr << "]\n";
        }
    }

    void check_text(const char *what, const std::string &got, const std::string &expected)
    {
        ++g_checks;
        if (got != expected)
        {
            ++g_failures;
            std::cerr << "FAIL " << what << ": got '" << got << "' expected '" << expected << "'\n";
        }
    }

    void append_utf8(std::string &out, uint32_t cp)
    {
        if (cp < 0x80u)
        {
            out.push_back(static_cast<char>(cp));
        }
        else if (cp < 0x800u)
        {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        else if (cp < 0x10000u)
        {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        else
        {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    lajilao::gguf::Value text_value(const std::string &s)
    {
        lajilao::gguf::Value v;
        v.kind = lajilao::gguf::Kind::Text;
        v.text = s;
        return v;
    }

    lajilao::gguf::Value u32_value(uint32_t x)
    {
        lajilao::gguf::Value v;
        v.kind = lajilao::gguf::Kind::U32;
        std::memcpy(v.raw.data(), &x, sizeof(x));
        return v;
    }

    lajilao::gguf::Value i32_value(int32_t x)
    {
        lajilao::gguf::Value v;
        v.kind = lajilao::gguf::Kind::I32;
        std::memcpy(v.raw.data(), &x, sizeof(x));
        return v;
    }

    lajilao::gguf::Value bool_value(bool x)
    {
        lajilao::gguf::Value v;
        v.kind = lajilao::gguf::Kind::Bool;
        v.raw[0] = x ? 1 : 0;
        return v;
    }

    lajilao::gguf::Value list_value(lajilao::gguf::Kind item_kind,
                                      std::vector<lajilao::gguf::Value> items)
    {
        lajilao::gguf::Value v;
        v.kind = lajilao::gguf::Kind::List;
        v.item_kind = item_kind;
        v.items = std::move(items);
        return v;
    }

    void add_attr(lajilao::gguf::ModelIndex &idx, const std::string &key,
                  lajilao::gguf::Value value)
    {
        lajilao::gguf::Attribute a;
        a.key = key;
        a.value = std::move(value);
        idx.attributes.push_back(std::move(a));
    }

    lajilao::gguf::ModelIndex make_synthetic_index()
    {
        // Standard GPT-2 byte -> unicode mapping.
        const uint32_t kMissing[3][2] = {{0, 32}, {127, 160}, {173, 173}};
        auto is_direct = [&](int b) -> bool
        {
            for (const auto &r : kMissing)
                if (b >= static_cast<int>(r[0]) && b <= static_cast<int>(r[1]))
                    return false;
            return true;
        };
        std::vector<std::string> tokens;
        std::vector<lajilao::gguf::Value> token_vals;
        std::vector<lajilao::gguf::Value> type_vals;
        int n = 0;
        for (int b = 0; b < 256; ++b)
        {
            const uint32_t cp = is_direct(b) ? static_cast<uint32_t>(b)
                                              : static_cast<uint32_t>(256 + n++);
            std::string s;
            append_utf8(s, cp);
            tokens.push_back(s);
            token_vals.push_back(text_value(s));
            type_vals.push_back(i32_value(1));
        }
        // merge "h e" -> "he" at id 256
        tokens.push_back("he");
        token_vals.push_back(text_value("he"));
        type_vals.push_back(i32_value(1));
        // special tokens: 257 <|eom|>, 258 <|bos|>
        tokens.push_back("<|eom|>");
        token_vals.push_back(text_value("<|eom|>"));
        type_vals.push_back(i32_value(3));
        tokens.push_back("<|bos|>");
        token_vals.push_back(text_value("<|bos|>"));
        type_vals.push_back(i32_value(3));

        lajilao::gguf::ModelIndex idx;
        add_attr(idx, "tokenizer.ggml.model", text_value("gpt2"));
        add_attr(idx, "tokenizer.ggml.tokens",
                 list_value(lajilao::gguf::Kind::Text, std::move(token_vals)));
        add_attr(idx, "tokenizer.ggml.token_type",
                 list_value(lajilao::gguf::Kind::I32, std::move(type_vals)));
        add_attr(idx, "tokenizer.ggml.merges",
                 list_value(lajilao::gguf::Kind::Text, {text_value("h e")}));
        add_attr(idx, "tokenizer.ggml.bos_token_id", u32_value(258));
        add_attr(idx, "tokenizer.ggml.eos_token_id", u32_value(257));
        add_attr(idx, "tokenizer.ggml.padding_token_id", u32_value(258));
        add_attr(idx, "tokenizer.ggml.add_bos_token", bool_value(true));
        add_attr(idx, "tokenizer.ggml.add_sep_token", bool_value(false));
        return idx;
    }

    lajilao::gguf::ModelIndex make_merge_test_index()
    {
        const uint32_t kMissing[3][2] = {{0, 32}, {127, 160}, {173, 173}};
        auto is_direct = [&](int b) -> bool
        {
            for (const auto &r : kMissing)
                if (b >= static_cast<int>(r[0]) && b <= static_cast<int>(r[1]))
                    return false;
            return true;
        };
        std::vector<std::string> tokens;
        std::vector<lajilao::gguf::Value> token_vals;
        std::vector<lajilao::gguf::Value> type_vals;
        int n = 0;
        for (int b = 0; b < 256; ++b)
        {
            const uint32_t cp = is_direct(b) ? static_cast<uint32_t>(b)
                                              : static_cast<uint32_t>(256 + n++);
            std::string s;
            append_utf8(s, cp);
            tokens.push_back(s);
            token_vals.push_back(text_value(s));
            type_vals.push_back(i32_value(1));
        }
        const char *extra[] = {"he", "ll", "hell", "hello", "aa", "aaa"};
        for (const char *s : extra)
        {
            tokens.push_back(s);
            token_vals.push_back(text_value(s));
            type_vals.push_back(i32_value(1));
        }
        lajilao::gguf::ModelIndex idx;
        add_attr(idx, "tokenizer.ggml.model", text_value("gpt2"));
        add_attr(idx, "tokenizer.ggml.tokens",
                 list_value(lajilao::gguf::Kind::Text, std::move(token_vals)));
        add_attr(idx, "tokenizer.ggml.token_type",
                 list_value(lajilao::gguf::Kind::I32, std::move(type_vals)));
        add_attr(idx, "tokenizer.ggml.merges",
                 list_value(lajilao::gguf::Kind::Text,
                            {text_value("h e"), text_value("l l"), text_value("he ll"),
                             text_value("hell o"), text_value("a a"), text_value("aa a")}));
        add_attr(idx, "tokenizer.ggml.add_bos_token", bool_value(false));
        add_attr(idx, "tokenizer.ggml.add_sep_token", bool_value(false));
        return idx;
    }

    void test_merges()
    {
        const auto idx = make_merge_test_index();
        const auto tok = lajilao::Tokenizer::from_index(idx);
        // h e -> 256, l l -> 257, he ll -> 258, hell o -> 259
        check_ids("multi-merge hello", tok.encode("hello", false), {259});
        // Leftmost-lowest-rank tie rule on overlapping pairs: [aa][aa], [aa][aaa].
        check_ids("merge overlap aaaa", tok.encode("aaaa", false), {260, 260});
        check_ids("merge overlap aaaaa", tok.encode("aaaaa", false), {260, 261});
        check_ids("merge prefix helloo", tok.encode("helloo", false), {259, 111});
    }

    void test_synthetic()
    {
        const auto idx = make_synthetic_index();
        const auto tok = lajilao::Tokenizer::from_index(idx);
        CHECK(tok.vocab_size() == 259);
        CHECK(tok.bos_id() == 258);
        CHECK(tok.add_bos_token());
        CHECK(tok.is_special(257));
        CHECK(!tok.is_special(static_cast<int32_t>('h')));
        CHECK(tok.token_text(257) == "<|eom|>");

        check_ids("synthetic hello with bos", tok.encode("hello", true), {258, 256, 108, 108, 111});
        check_ids("synthetic hello no bos", tok.encode("hello", false), {256, 108, 108, 111});
        check_ids("synthetic special split", tok.encode("he<|eom|>llo", false),
                  {256, 257, 108, 108, 111});
        check_text("synthetic decode skip special",
                   tok.decode({258, 256, 108, 108, 111, 257}, true), "hello");
        check_text("synthetic decode keep special",
                   tok.decode({258, 256, 108, 108, 111, 257}, false), "<|bos|>hello<|eom|>");
        const std::string uni = "中文 😀";
        check_text("synthetic unicode roundtrip", tok.decode(tok.encode(uni, false), true), uni);

        // Concurrent encode/decode must be deterministic and thread-safe.
        const std::vector<std::string> inputs = {
            "hello", "he<|eom|>llo", "中文 😀", "  multiple   spaces\nnewline\r\nend"};
        std::vector<std::vector<int32_t>> expected;
        for (const auto &s : inputs)
            expected.push_back(tok.encode(s, true));
        std::vector<std::thread> threads;
        std::vector<int> failures(8, 0);
        for (int t = 0; t < 8; ++t)
        {
            threads.emplace_back([&, t]()
            {
                for (int r = 0; r < 200; ++r)
                {
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (tok.encode(inputs[i], true) != expected[i])
                            ++failures[static_cast<size_t>(t)];
                    }
                }
            });
        }
        for (auto &th : threads)
            th.join();
        for (int f : failures)
            CHECK(f == 0);
    }

    bool file_exists(const char *path)
    {
        struct stat st{};
        return ::stat(path, &st) == 0 && S_ISREG(st.st_mode);
    }

    void test_real_model_if_present()
    {
        const char *env_path = std::getenv("LAJILAO_GLIMMER_MODEL");
        const std::string path = (env_path && env_path[0])
                                     ? std::string(env_path)
                                     : std::string("/root/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
        if (!file_exists(path.c_str()))
        {
            std::cout << "SKIP real-model tokenizer tests (model not found: " << path << ")\n";
            return;
        }
        const auto tok = lajilao::Tokenizer::from_gguf_file(path);
        CHECK(tok.vocab_size() == 202048);
        CHECK(tok.bos_id() == 200000);
        CHECK(tok.eos_id() == 200001);
        CHECK(tok.eot_id() == 200008);
        CHECK(tok.pad_id() == 200018);
        CHECK(tok.add_bos_token());

        check_ids("hello world with bos", tok.encode("Hello, world!", true),
                  {200000, 19873, 24, 3817, 13});
        check_ids("hello world no bos", tok.encode("Hello, world!", false),
                  {19873, 24, 3817, 13});
        check_ids("france prompt", tok.encode("The capital of France is Paris.", true),
                  {200000, 954, 7963, 323, 11698, 373, 13796, 26});
        check_ids("special inside text", tok.encode("hello<|eom|>world", true),
                  {200000, 25681, 200007, 27349});
        check_ids("special reserved", tok.encode("hello<|reserved_special_token_2|>world", true),
                  {200000, 25681, 200002, 27349});
        check_ids("contractions", tok.encode("I'm we're they'll DON'T", true),
                  {200000, 23752, 21594, 94506, 93885, 59842});
        check_ids("digits unicode", tok.encode("123456 １２３", true),
                  {200000, 7235, 19596, 220, 27022, 31568, 42901});
        check_ids("spaces newlines", tok.encode("  multiple   spaces\nnewline\r\nend", true),
                  {200000, 220, 6146, 256, 15174, 198, 116600, 13266, 431});
        check_ids("chinese punctuation", tok.encode("中文测试，你好！", true),
                  {200000, 54350, 25317, 21506, 4219, 7346});
        check_ids("emoji", tok.encode("emoji 😀 test", true),
                  {200000, 80484, 51358, 222, 1600});
        check_ids("foobar", tok.encode("foobar", true), {200000, 139304});
        check_ids("slash crlf", tok.encode("foo/bar\r\nbaz", true),
                  {200000, 16662, 94889, 13266, 84251});
        check_ids("space newline space", tok.encode(" \n ", true), {200000, 1102, 220});
        check_ids("existing bos token", tok.encode("<|begin_of_text|>Hi", true),
                  {200000, 200000, 25181});
        check_ids("existing bos token no bos", tok.encode("<|begin_of_text|>Hi", false),
                  {200000, 25181});
        check_ids("unmatched special-like", tok.encode("<|foo|>", true),
                  {200000, 40, 104, 16662, 159276});

        check_text("decode skip special",
                   tok.decode({200000, 13796, 26}, true), " Paris.");
        check_text("decode keep special",
                   tok.decode({200000, 13796, 26}, false), "<|begin_of_text|> Paris.");
        check_text("decode pad keep special",
                   tok.decode({200018}, false), "<|finetune_right_pad|>");
        check_text("decode pad skip special", tok.decode({200018}, true), "");

        const std::vector<std::string> samples = {
            "Hello, world!",
            "The capital of France is Paris.",
            "hello<|eom|>world",
            "I'm we're they'll DON'T",
            "123456 １２３",
            "  multiple   spaces\nnewline\r\nend",
            "中文测试，你好！",
            "emoji 😀 test",
            "foobar",
            "foo/bar\r\nbaz",
            "<|begin_of_text|>Hi",
            "<|foo|>",
        };
        for (const auto &s : samples)
        {
            const auto ids = tok.encode(s, false);
            check_text("roundtrip", tok.decode(ids, false), s);
        }
    }

} // namespace

int main()
{
    try
    {
        test_merges();
        test_synthetic();
        test_real_model_if_present();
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
