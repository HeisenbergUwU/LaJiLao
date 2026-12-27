#pragma once

// UTF-8 helpers for streaming token output and monitor JSON serialization.
// Tokenizers can split a multi-byte code point across tokens, so streaming
// emission must hold back an incomplete trailing sequence; monitor records
// must always serialize valid UTF-8 (original bytes may be arbitrary).
#include <cstddef>
#include <string>
#include <string_view>

namespace lajilao::server
{
    inline size_t utf8_sequence_length(unsigned char c)
    {
        if (c < 0x80)
            return 1;
        if (c >= 0xC2 && c <= 0xDF)
            return 2;
        if (c >= 0xE0 && c <= 0xEF)
            return 3;
        if (c >= 0xF0 && c <= 0xF4)
            return 4;
        return 0;
    }

    inline bool utf8_valid_sequence_at(std::string_view s, size_t i, size_t len)
    {
        if (len == 0 || i + len > s.size())
            return false;
        const unsigned char c0 = static_cast<unsigned char>(s[i]);
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if (len >= 2)
        {
            if ((c1 & 0xC0) != 0x80)
                return false;
            if (c0 == 0xE0 && c1 < 0xA0)
                return false;
            if (c0 == 0xED && c1 > 0x9F)
                return false;
            if (c0 == 0xF0 && c1 < 0x90)
                return false;
            if (c0 == 0xF4 && c1 > 0x8F)
                return false;
        }
        for (size_t k = 2; k < len; ++k)
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80)
                return false;
        return true;
    }

    // Longest prefix ending on a complete UTF-8 code point boundary. An invalid
    // byte is treated as complete (for the sanitizer to replace) while an
    // incomplete multi-byte tail is held back for the next token.
    inline size_t utf8_safe_prefix_len(std::string_view s)
    {
        size_t i = 0;
        size_t complete = 0;
        const size_t n = s.size();
        while (i < n)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80)
            {
                ++i;
                complete = i;
                continue;
            }
            const size_t len = utf8_sequence_length(c);
            if (len == 0)
            {
                ++i;
                complete = i;
                continue;
            }
            if (i + len > n)
                break;
            if (!utf8_valid_sequence_at(s, i, len))
            {
                ++i;
                complete = i;
                continue;
            }
            i += len;
            complete = i;
        }
        return complete;
    }

    // Returns valid UTF-8, replacing malformed bytes/sequences with U+FFFD.
    inline std::string utf8_sanitize(std::string_view s)
    {
        static constexpr char kReplacement[] = "\xEF\xBF\xBD";
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        const size_t n = s.size();
        while (i < n)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80)
            {
                out.push_back(static_cast<char>(c));
                ++i;
                continue;
            }
            const size_t len = utf8_sequence_length(c);
            if (len != 0 && i + len <= n && utf8_valid_sequence_at(s, i, len))
            {
                out.append(s.data() + i, len);
                i += len;
                continue;
            }
            out.append(kReplacement, sizeof(kReplacement) - 1);
            ++i;
        }
        return out;
    }
} // namespace lajilao::server
