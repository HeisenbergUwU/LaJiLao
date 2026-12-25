#pragma once

#include "lajilao/core/gguf.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lajilao
{

    // Pure C++ GPT-2 byte-level BPE tokenizer for Muse-Glimmer 1.5 (GGUF metadata).
    // No runtime Python or tokenizer.json dependency.
    class Tokenizer
    {
    public:
        static Tokenizer from_gguf_file(const std::string &model_path);
        static Tokenizer from_index(const gguf::ModelIndex &index);

        ~Tokenizer();
        Tokenizer(const Tokenizer &) = delete;
        Tokenizer &operator=(const Tokenizer &) = delete;
        Tokenizer(Tokenizer &&) noexcept;
        Tokenizer &operator=(Tokenizer &&) noexcept;

        // GPT-2 byte-level BPE encode. Special/added tokens in `text` are recognized as
        // isolated token ids. When add_special_tokens is true and GGUF add_bos_token is set,
        // prepends bos_id (matches the model's post-processor).
        std::vector<int32_t> encode(const std::string &text, bool add_special_tokens = true) const;

        // Decode token ids to UTF-8 text. skip_special_tokens drops control/added tokens.
        std::string decode(const std::vector<int32_t> &ids, bool skip_special_tokens = true) const;

        int32_t vocab_size() const;
        int32_t bos_id() const;
        int32_t eos_id() const;
        int32_t eot_id() const;
        int32_t pad_id() const;
        bool add_bos_token() const;
        bool is_special(int32_t id) const;
        const std::string &token_text(int32_t id) const;

    private:
        struct Impl;
        explicit Tokenizer(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

} // namespace lajilao
