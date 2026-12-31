#include "lajilao/core/tokenizer.hpp"

#include "lajilao/core/tokenizer_unicode_tables.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace lajilao
{
    namespace
    {

        // Predicates over detail::unicode_mask() bits used by the
        // pre-tokenization rules (see tokenizer_unicode_tables.hpp).
        inline bool is_letter(uint8_t m) noexcept
        {
            return (m & (detail::kUnicodeLu | detail::kUnicodeLl | detail::kUnicodeLt |
                         detail::kUnicodeLm | detail::kUnicodeLo)) != 0;
        }
        inline bool is_number(uint8_t m) noexcept { return (m & detail::kUnicodeN) != 0; }
        inline bool is_upper_class(uint8_t m) noexcept
        {
            return (m & (detail::kUnicodeLu | detail::kUnicodeLt | detail::kUnicodeLm |
                         detail::kUnicodeLo | detail::kUnicodeM)) != 0;
        }
        inline bool is_lower_class(uint8_t m) noexcept
        {
            return (m & (detail::kUnicodeLl | detail::kUnicodeLm | detail::kUnicodeLo |
                         detail::kUnicodeM)) != 0;
        }
        inline bool is_space(uint8_t m) noexcept { return (m & detail::kUnicodeWS) != 0; }
        inline bool is_newline(uint32_t cp) noexcept { return cp == '\r' || cp == '\n'; }
        inline bool is_not_crlf_L_N(uint32_t cp, uint8_t m) noexcept
        {
            return !is_newline(cp) && !is_letter(m) && !is_number(m);
        }
        inline bool is_not_ws_L_N(uint32_t cp, uint8_t m) noexcept
        {
            (void)cp;
            return !is_space(m) && !is_letter(m) && !is_number(m);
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

        // Split one UTF-8 codepoint; returns length in bytes (1..4).
        size_t next_utf8_cp(const std::string &s, size_t i, uint32_t &cp)
        {
            const uint8_t b0 = static_cast<uint8_t>(s[i]);
            if (b0 < 0x80u)
            {
                cp = b0;
                return 1;
            }
            if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size())
            {
                cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
                return 2;
            }
            if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size())
            {
                cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
                return 3;
            }
            if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size())
            {
                cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
                return 4;
            }
            cp = 0xFFFDu;
            return 1;
        }

        const std::vector<uint8_t> &bmp_mask_table()
        {
            static const std::vector<uint8_t> table = []()
            {
                std::vector<uint8_t> v(0x10000u);
                for (uint32_t cp = 0; cp < 0x10000u; ++cp)
                    v[cp] = static_cast<uint8_t>(detail::unicode_mask(cp));
                return v;
            }();
            return table;
        }

        inline uint8_t codepoint_mask(uint32_t cp) noexcept
        {
            if (cp < 0x10000u)
                return bmp_mask_table()[cp];
            return static_cast<uint8_t>(detail::unicode_mask(cp));
        }

        inline uint32_t fnv1a_bytes(const char *data, size_t n) noexcept
        {
            uint32_t h = 2166136261u;
            for (size_t i = 0; i < n; ++i)
            {
                h ^= static_cast<uint8_t>(data[i]);
                h *= 16777619u;
            }
            return h;
        }

        size_t match_contraction(const std::vector<uint32_t> &cps, size_t pos, size_t end)
        {
            if (pos >= end || cps[pos] != '\'')
                return 0;
            if (pos + 1 >= end)
                return 0;
            auto lower_ascii = [](uint32_t c) -> uint32_t
            {
                return (c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c;
            };
            const uint32_t c1 = lower_ascii(cps[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
                return 2;
            if (pos + 2 < end)
            {
                const uint32_t c2 = lower_ascii(cps[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l'))
                    return 3;
            }
            return 0;
        }

        // Alternative 1: P? U* V+ contraction?
        bool match_alt1(const std::vector<uint32_t> &cps, const std::vector<uint8_t> &masks,
                        size_t pos, size_t end, size_t &out_len, bool tekken)
        {
            auto try_start = [&](size_t start) -> bool
            {
                if (start >= end)
                    return false;
                size_t max_u = start;
                while (max_u < end && is_upper_class(masks[max_u]))
                    ++max_u;
                for (size_t j = max_u;; --j)
                {
                    if (j < end && is_lower_class(masks[j]))
                    {
                        size_t v_end = j;
                        while (v_end < end && is_lower_class(masks[v_end]))
                            ++v_end;
                        const size_t c_len =
                            tekken ? 0 : match_contraction(cps, v_end, end);
                        const size_t final_end = v_end + c_len;
                        out_len = final_end - pos;
                        return true;
                    }
                    if (j == start)
                        break;
                }
                return false;
            };

            if (pos < end && is_not_crlf_L_N(cps[pos], masks[pos]))
            {
                if (try_start(pos + 1))
                    return true;
            }
            return try_start(pos);
        }

        // Alternative 2: P? U+ V* contraction?
        bool match_alt2(const std::vector<uint32_t> &cps, const std::vector<uint8_t> &masks,
                        size_t pos, size_t end, size_t &out_len, bool tekken)
        {
            auto try_start = [&](size_t start) -> bool
            {
                if (start >= end || !is_upper_class(masks[start]))
                    return false;
                size_t u_end = start;
                while (u_end < end && is_upper_class(masks[u_end]))
                    ++u_end;
                size_t v_end = u_end;
                while (v_end < end && is_lower_class(masks[v_end]))
                    ++v_end;
                const size_t c_len = tekken ? 0 : match_contraction(cps, v_end, end);
                const size_t final_end = v_end + c_len;
                out_len = final_end - pos;
                return true;
            };

            if (pos < end && is_not_crlf_L_N(cps[pos], masks[pos]))
            {
                if (try_start(pos + 1))
                    return true;
            }
            return try_start(pos);
        }

        // Matches the model's Split regex: o200k/llama3 style by default, or
        // Tekken style (single-digit \p{N}, no contraction suffix) when enabled.
        size_t match_piece(const std::vector<uint32_t> &cps, const std::vector<uint8_t> &masks,
                           size_t pos, size_t end, bool tekken)
        {
            size_t len = 0;
            // 1) P? U* V+ contraction?
            if (match_alt1(cps, masks, pos, end, len, tekken))
                return len;
            // 2) P? U+ V* contraction?
            if (match_alt2(cps, masks, pos, end, len, tekken))
                return len;
            // 3) \p{N}{1,3} (o200k) or \p{N} (tekken)
            if (is_number(masks[pos]))
            {
                size_t n = 1;
                if (!tekken)
                    while (n < 3 && pos + n < end && is_number(masks[pos + n]))
                        ++n;
                return n;
            }
            // 4) ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
            {
                size_t p = pos;
                if (p < end && cps[p] == ' ' && p + 1 < end && is_not_ws_L_N(cps[p + 1], masks[p + 1]))
                    p += 1;
                if (p < end && is_not_ws_L_N(cps[p], masks[p]))
                {
                    size_t q = p + 1;
                    while (q < end && is_not_ws_L_N(cps[q], masks[q]))
                        ++q;
                    while (q < end && (cps[q] == '\r' || cps[q] == '\n' || cps[q] == '/'))
                        ++q;
                    return q - pos;
                }
                if (p != pos)
                {
                    // Optional leading space matched but class+ failed: try without it.
                    if (is_not_ws_L_N(cps[pos], masks[pos]))
                    {
                        size_t q = pos + 1;
                        while (q < end && is_not_ws_L_N(cps[q], masks[q]))
                            ++q;
                        while (q < end && (cps[q] == '\r' || cps[q] == '\n' || cps[q] == '/'))
                            ++q;
                        return q - pos;
                    }
                }
            }
            // 5) \s*[\r\n]+
            {
                size_t end_ws = pos;
                while (end_ws < end && is_space(masks[end_ws]))
                    ++end_ws;
                if (end_ws > pos)
                {
                    for (size_t s = end_ws; s > pos;)
                    {
                        --s;
                        if (is_newline(cps[s]))
                        {
                            size_t m_end = s + 1;
                            while (m_end < end && is_newline(cps[m_end]))
                                ++m_end;
                            return m_end - pos;
                        }
                    }
                }
            }
            // 6) \s+(?!\S)
            {
                size_t end_ws = pos;
                while (end_ws < end && is_space(masks[end_ws]))
                    ++end_ws;
                const size_t run = end_ws - pos;
                if (run > 0)
                {
                    if (end_ws == end)
                        return run;
                    if (run >= 2)
                        return run - 1;
                }
            }
            // 7) \s+
            {
                size_t end_ws = pos;
                while (end_ws < end && is_space(masks[end_ws]))
                    ++end_ws;
                if (end_ws > pos)
                    return end_ws - pos;
            }
            // Fallback: consume one codepoint so we always make progress.
            return 1;
        }

    } // namespace

    struct Tokenizer::Impl
    {
        struct MergeEntry
        {
            int32_t rank;
            int32_t merged_id;
        };

        struct EncodeScratch
        {
            struct Node
            {
                int32_t token;
                int32_t prev;
                int32_t next;
            };
            struct HeapEntry
            {
                int32_t rank;
                int32_t pos;
                int32_t left_id;
                int32_t right_id;
                int32_t next_pos;
                int32_t merged_id;
            };

            std::string encoded;
            std::vector<uint32_t> cps;
            std::vector<size_t> offsets;
            std::vector<uint8_t> masks;
            std::vector<Node> nodes;
            std::vector<HeapEntry> heap;
        };

        // Open-addressing hash table for token string -> id. Entries point into
        // the stable `tokens` storage; the hash can be supplied by callers that
        // already computed it while building the byte-level encoded piece.
        struct VocabTable
        {
            struct Entry
            {
                const char *data = nullptr;
                uint32_t len = 0;
                uint32_t hash = 0;
                int32_t id = -1;
            };
            std::vector<Entry> slots;
            size_t mask = 0;

            void reset(size_t count)
            {
                size_t cap = 16;
                while (cap < count * 2)
                    cap <<= 1;
                slots.assign(cap, Entry{});
                mask = cap - 1;
            }

            void insert(const std::string &tok, int32_t id)
            {
                const uint32_t h = fnv1a_bytes(tok.data(), tok.size());
                size_t idx = h & mask;
                while (slots[idx].id >= 0)
                {
                    const Entry &e = slots[idx];
                    if (e.len == tok.size() && e.hash == h &&
                        std::memcmp(e.data, tok.data(), tok.size()) == 0)
                        return;
                    idx = (idx + 1) & mask;
                }
                slots[idx] = Entry{tok.data(), static_cast<uint32_t>(tok.size()), h, id};
            }

            bool find(std::string_view key, uint32_t h, int32_t &out_id) const
            {
                size_t idx = h & mask;
                while (slots[idx].id >= 0)
                {
                    const Entry &e = slots[idx];
                    if (e.len == key.size() && e.hash == h &&
                        (key.empty() || std::memcmp(e.data, key.data(), key.size()) == 0))
                    {
                        out_id = e.id;
                        return true;
                    }
                    idx = (idx + 1) & mask;
                }
                return false;
            }

            bool find(std::string_view key, int32_t &out_id) const
            {
                return find(key, fnv1a_bytes(key.data(), key.size()), out_id);
            }
        };

        // Open-addressing table for merge rules keyed by token id pair.
        struct MergeTable
        {
            struct Entry
            {
                uint64_t key = 0;
                int32_t rank = -1;
                int32_t merged_id = -1;
            };
            std::vector<Entry> slots;
            size_t mask = 0;

            static uint64_t mix(uint64_t x)
            {
                x ^= x >> 33;
                x *= 0xff51afd7ed558ccdULL;
                x ^= x >> 33;
                return x;
            }

            void reset(size_t count)
            {
                size_t cap = 16;
                while (cap < count * 2)
                    cap <<= 1;
                slots.assign(cap, Entry{});
                mask = cap - 1;
            }

            void insert(uint64_t key, int32_t rank, int32_t merged_id)
            {
                size_t idx = static_cast<size_t>(mix(key)) & mask;
                while (slots[idx].rank >= 0)
                {
                    if (slots[idx].key == key)
                        return;
                    idx = (idx + 1) & mask;
                }
                slots[idx] = Entry{key, rank, merged_id};
            }

            bool find(uint64_t key, int32_t &out_rank, int32_t &out_merged) const
            {
                size_t idx = static_cast<size_t>(mix(key)) & mask;
                while (slots[idx].rank >= 0)
                {
                    const Entry &e = slots[idx];
                    if (e.key == key)
                    {
                        out_rank = e.rank;
                        out_merged = e.merged_id;
                        return true;
                    }
                    idx = (idx + 1) & mask;
                }
                return false;
            }
        };

        std::vector<std::string> tokens;
        std::vector<int32_t> token_types;
        std::vector<uint8_t> is_special;
        VocabTable vocab;
        MergeTable merge_map;
        bool tekken_pre = false;
        std::vector<std::pair<std::string, int32_t>> special_list; // sorted by length desc
        std::array<uint32_t, 256> byte_to_cp{};
        std::array<std::string, 256> byte_token;
        std::array<std::array<char, 2>, 256> byte_enc_char{};
        std::array<uint8_t, 256> byte_enc_len{};
        std::array<int32_t, 256> byte_to_vocab{};
        std::array<int16_t, 512> cp_to_byte{};
        int32_t bos_id = -1;
        int32_t eos_id = -1;
        int32_t eot_id = -1;
        int32_t pad_id = -1;
        bool add_bos = false;
        bool add_sep = false;
        int vocab_size = 0;

        void build_byte_map()
        {
            std::array<bool, 256> direct{};
            for (int b = 33; b <= 126; ++b)
                direct[static_cast<size_t>(b)] = true;
            for (int b = 161; b <= 172; ++b)
                direct[static_cast<size_t>(b)] = true;
            for (int b = 174; b <= 255; ++b)
                direct[static_cast<size_t>(b)] = true;
            int n = 0;
            cp_to_byte.fill(-1);
            for (int b = 0; b < 256; ++b)
            {
                uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b)
                                                             : static_cast<uint32_t>(256 + n++);
                byte_to_cp[static_cast<size_t>(b)] = cp;
                std::string s;
                append_utf8(s, cp);
                byte_token[static_cast<size_t>(b)] = std::move(s);
                const size_t si = static_cast<size_t>(b);
                byte_enc_len[si] = static_cast<uint8_t>(byte_token[si].size());
                byte_enc_char[si][0] = byte_token[si][0];
                byte_enc_char[si][1] =
                    byte_token[si].size() > 1 ? byte_token[si][1] : '\0';
                if (cp < cp_to_byte.size())
                    cp_to_byte[cp] = static_cast<int16_t>(b);
            }
        }

        void encode_piece(const char *data, size_t n, EncodeScratch &scratch,
                          std::vector<int32_t> &out) const
        {
            if (n == 0)
                return;
            if (n == 1)
            {
                out.push_back(byte_to_vocab[static_cast<uint8_t>(data[0])]);
                return;
            }
            // Build the byte-level encoded string once for the ignore_merges fast path.
            std::string &encoded = scratch.encoded;
            encoded.clear();
            encoded.reserve(n * 2);
            uint32_t hash = 2166136261u;
            for (size_t i = 0; i < n; ++i)
            {
                const uint8_t b = static_cast<uint8_t>(data[i]);
                const size_t si = static_cast<size_t>(b);
                if (byte_enc_len[si] == 1)
                {
                    const char c = byte_enc_char[si][0];
                    encoded.push_back(c);
                    hash ^= static_cast<uint8_t>(c);
                    hash *= 16777619u;
                }
                else
                {
                    const char c0 = byte_enc_char[si][0];
                    const char c1 = byte_enc_char[si][1];
                    encoded.push_back(c0);
                    encoded.push_back(c1);
                    hash ^= static_cast<uint8_t>(c0);
                    hash *= 16777619u;
                    hash ^= static_cast<uint8_t>(c1);
                    hash *= 16777619u;
                }
            }
            // tokenizer.json model.ignore_merges == true for this model.
            int32_t whole_id = -1;
            if (vocab.find(std::string_view(encoded), hash, whole_id))
            {
                out.push_back(whole_id);
                return;
            }

            // Every input byte maps bijectively to a single byte-level token id.
            // Run BPE over a doubly linked list with a lazy min-heap ordered by
            // (rank, position), which matches the classic leftmost-lowest-rank rule.
            auto &nodes = scratch.nodes;
            nodes.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                nodes[i] = EncodeScratch::Node{
                    byte_to_vocab[static_cast<uint8_t>(data[i])],
                    static_cast<int32_t>(i) - 1,
                    i + 1 < n ? static_cast<int32_t>(i + 1) : -1};
            }
            auto &heap = scratch.heap;
            heap.clear();
            heap.reserve(n);
            const auto heap_cmp = [](const EncodeScratch::HeapEntry &a,
                                     const EncodeScratch::HeapEntry &b)
            {
                if (a.rank != b.rank)
                    return a.rank > b.rank;
                return a.pos > b.pos;
            };
            auto push_pair = [&](int32_t pos)
            {
                if (pos < 0)
                    return;
                const int32_t next = nodes[static_cast<size_t>(pos)].next;
                if (next < 0)
                    return;
                const int32_t left_id = nodes[static_cast<size_t>(pos)].token;
                const int32_t right_id = nodes[static_cast<size_t>(next)].token;
                if (left_id < 0 || right_id < 0)
                    return;
                const uint64_t key =
                    (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32) |
                    static_cast<uint32_t>(right_id);
                int32_t rank = 0;
                int32_t merged = 0;
                if (!merge_map.find(key, rank, merged))
                    return;
                heap.push_back(EncodeScratch::HeapEntry{rank, pos, left_id, right_id, next,
                                                        merged});
                std::push_heap(heap.begin(), heap.end(), heap_cmp);
            };
            for (size_t i = 0; i + 1 < n; ++i)
                push_pair(static_cast<int32_t>(i));

            while (!heap.empty())
            {
                std::pop_heap(heap.begin(), heap.end(), heap_cmp);
                const EncodeScratch::HeapEntry entry = heap.back();
                heap.pop_back();
                EncodeScratch::Node &left = nodes[static_cast<size_t>(entry.pos)];
                if (left.next != entry.next_pos || left.token != entry.left_id)
                    continue;
                EncodeScratch::Node &right = nodes[static_cast<size_t>(entry.next_pos)];
                if (right.token != entry.right_id)
                    continue;
                const int32_t after = right.next;
                left.token = entry.merged_id;
                left.next = after;
                if (after >= 0)
                    nodes[static_cast<size_t>(after)].prev = entry.pos;
                // Invalidate the removed node so its stale heap entries are skipped.
                right.token = -1;
                right.prev = -1;
                right.next = -1;
                if (left.prev >= 0)
                    push_pair(left.prev);
                push_pair(entry.pos);
            }
            for (int32_t pos = 0; pos >= 0;)
            {
                const EncodeScratch::Node &node = nodes[static_cast<size_t>(pos)];
                if (node.token < 0)
                    throw std::runtime_error("tokenizer: BPE produced unknown token");
                out.push_back(node.token);
                pos = node.next;
            }
        }

        void encode_normal(const char *data, size_t len, EncodeScratch &scratch,
                           std::vector<int32_t> &out) const
        {
            if (len == 0)
                return;
            const std::string_view view(data, len);
            // Decode into reusable buffers.
            scratch.cps.clear();
            scratch.offsets.clear();
            scratch.cps.reserve(len);
            scratch.offsets.reserve(len + 1);
            size_t i = 0;
            while (i < view.size())
            {
                const uint8_t b0 = static_cast<uint8_t>(view[i]);
                scratch.offsets.push_back(i);
                if (b0 < 0x80u)
                {
                    scratch.cps.push_back(b0);
                    i += 1;
                }
                else if ((b0 & 0xE0u) == 0xC0u && i + 1 < view.size())
                {
                    const uint8_t b1 = static_cast<uint8_t>(view[i + 1]);
                    if ((b1 & 0xC0u) != 0x80u)
                    {
                        scratch.cps.push_back(0xFFFDu);
                        i += 1;
                    }
                    else
                    {
                        scratch.cps.push_back((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                                              static_cast<uint32_t>(b1 & 0x3Fu));
                        i += 2;
                    }
                }
                else if ((b0 & 0xF0u) == 0xE0u && i + 2 < view.size())
                {
                    const uint8_t b1 = static_cast<uint8_t>(view[i + 1]);
                    const uint8_t b2 = static_cast<uint8_t>(view[i + 2]);
                    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
                    {
                        scratch.cps.push_back(0xFFFDu);
                        i += 1;
                    }
                    else
                    {
                        scratch.cps.push_back((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                              (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                              static_cast<uint32_t>(b2 & 0x3Fu));
                        i += 3;
                    }
                }
                else if ((b0 & 0xF8u) == 0xF0u && i + 3 < view.size())
                {
                    const uint8_t b1 = static_cast<uint8_t>(view[i + 1]);
                    const uint8_t b2 = static_cast<uint8_t>(view[i + 2]);
                    const uint8_t b3 = static_cast<uint8_t>(view[i + 3]);
                    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
                        (b3 & 0xC0u) != 0x80u)
                    {
                        scratch.cps.push_back(0xFFFDu);
                        i += 1;
                    }
                    else
                    {
                        scratch.cps.push_back((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                              (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                              (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                                              static_cast<uint32_t>(b3 & 0x3Fu));
                        i += 4;
                    }
                }
                else
                {
                    scratch.cps.push_back(0xFFFDu);
                    i += 1;
                }
            }
            scratch.offsets.push_back(view.size());

            // Classify each codepoint once; the pre-tokenizer scans masks repeatedly.
            scratch.masks.resize(scratch.cps.size());
            for (size_t k = 0; k < scratch.cps.size(); ++k)
                scratch.masks[k] = codepoint_mask(scratch.cps[k]);
            size_t pos = 0;
            while (pos < scratch.cps.size())
            {
                const size_t piece_len =
                    match_piece(scratch.cps, scratch.masks, pos, scratch.cps.size(), tekken_pre);
                const size_t byte_begin = scratch.offsets[pos];
                const size_t byte_end = scratch.offsets[pos + piece_len];
                encode_piece(data + byte_begin, byte_end - byte_begin, scratch, out);
                pos += piece_len;
            }
        }

        int32_t match_special(const std::string &text, size_t pos, size_t &match_len) const
        {
            for (const auto &entry : special_list)
            {
                const size_t n = entry.first.size();
                if (pos + n <= text.size() &&
                    text.compare(pos, n, entry.first) == 0)
                {
                    match_len = n;
                    return entry.second;
                }
            }
            return -1;
        }

        void load_metadata(const gguf::ModelIndex &index)
        {
            const auto model_opt = index.text("tokenizer.ggml.model");
            if (!model_opt || *model_opt != "gpt2")
            {
                std::string got = model_opt ? std::string(*model_opt) : std::string("<missing>");
                throw std::runtime_error("unsupported tokenizer.ggml.model '" + got +
                                         "', expected 'gpt2'");
            }
            const auto pre_opt = index.text("tokenizer.ggml.pre");
            tekken_pre = pre_opt && (*pre_opt == "tekken" || *pre_opt == "pixtral");
            const gguf::Value *tokens_v = index.attribute("tokenizer.ggml.tokens");
            if (!tokens_v || tokens_v->kind != gguf::Kind::List ||
                tokens_v->item_kind != gguf::Kind::Text)
                throw std::runtime_error("GGUF missing tokenizer.ggml.tokens text list");
            const auto &token_items = tokens_v->items;
            vocab_size = static_cast<int>(token_items.size());
            if (vocab_size <= 0)
                throw std::runtime_error("tokenizer.ggml.tokens is empty");

            const gguf::Value *types_v = index.attribute("tokenizer.ggml.token_type");
            if (!types_v || types_v->kind != gguf::Kind::List ||
                types_v->items.size() != token_items.size())
                throw std::runtime_error("GGUF missing/mismatched tokenizer.ggml.token_type list");

            tokens.resize(static_cast<size_t>(vocab_size));
            token_types.resize(static_cast<size_t>(vocab_size));
            is_special.assign(static_cast<size_t>(vocab_size), 0);
            special_list.reserve(32);

            for (int i = 0; i < vocab_size; ++i)
                tokens[static_cast<size_t>(i)] = token_items[static_cast<size_t>(i)].text;

            // Build vocab after tokens are in their final storage so pointers stay valid.
            vocab.reset(static_cast<size_t>(vocab_size));
            for (int i = 0; i < vocab_size; ++i)
            {
                const std::string &tok = tokens[static_cast<size_t>(i)];
                const int32_t tt = static_cast<int32_t>(types_v->items[static_cast<size_t>(i)].as_i64());
                token_types[static_cast<size_t>(i)] = tt;
                if (tt == 1)
                {
                    vocab.insert(tok, i);
                }
                else
                {
                    is_special[static_cast<size_t>(i)] = 1;
                    special_list.emplace_back(tok, i);
                }
            }
            std::sort(special_list.begin(), special_list.end(),
                      [](const auto &a, const auto &b)
                      {
                          if (a.first.size() != b.first.size())
                              return a.first.size() > b.first.size();
                          return a.second < b.second;
                      });

            const gguf::Value *merges_v = index.attribute("tokenizer.ggml.merges");
            if (!merges_v || merges_v->kind != gguf::Kind::List ||
                merges_v->item_kind != gguf::Kind::Text)
                throw std::runtime_error("GGUF missing tokenizer.ggml.merges text list");
            merge_map.reset(merges_v->items.size());
            std::string merged;
            for (size_t i = 0; i < merges_v->items.size(); ++i)
            {
                const std::string &m = merges_v->items[i].text;
                const size_t sp = m.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size())
                {
                    std::ostringstream msg;
                    msg << "malformed merge entry at index " << i;
                    throw std::runtime_error(msg.str());
                }
                const std::string_view a(m.data(), sp);
                const std::string_view b(m.data() + sp + 1, m.size() - sp - 1);
                int32_t id_a = -1;
                int32_t id_b = -1;
                if (vocab.find(a, id_a) && vocab.find(b, id_b))
                {
                    merged.clear();
                    merged.append(a.data(), a.size());
                    merged.append(b.data(), b.size());
                    int32_t id_m = -1;
                    if (vocab.find(std::string_view(merged), id_m))
                    {
                        const uint64_t key =
                            (static_cast<uint64_t>(static_cast<uint32_t>(id_a)) << 32) |
                            static_cast<uint32_t>(id_b);
                        merge_map.insert(key, static_cast<int32_t>(i), id_m);
                    }
                }
            }

            auto read_id = [&](const char *key, int32_t fallback) -> int32_t
            {
                const auto v = index.u64(key);
                if (!v)
                    return fallback;
                if (*v > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
                    throw std::runtime_error(std::string("token id out of range: ") + key);
                return static_cast<int32_t>(*v);
            };
            bos_id = read_id("tokenizer.ggml.bos_token_id", -1);
            eos_id = read_id("tokenizer.ggml.eos_token_id", -1);
            eot_id = read_id("tokenizer.ggml.eot_token_id", -1);
            pad_id = read_id("tokenizer.ggml.padding_token_id", -1);
            if (const gguf::Value *v = index.attribute("tokenizer.ggml.add_bos_token"))
                add_bos = v->as_bool();
            if (const gguf::Value *v = index.attribute("tokenizer.ggml.add_sep_token"))
                add_sep = v->as_bool();
            if (add_sep)
                throw std::runtime_error("add_sep_token=true is not supported by the GPT-2 tokenizer");

            build_byte_map();
            for (int b = 0; b < 256; ++b)
            {
                int32_t id = -1;
                if (!vocab.find(byte_token[static_cast<size_t>(b)], id))
                    throw std::runtime_error("tokenizer vocabulary is missing a byte token");
                byte_to_vocab[static_cast<size_t>(b)] = id;
            }
        }
    };

    Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
    Tokenizer::~Tokenizer() = default;
    Tokenizer::Tokenizer(Tokenizer &&) noexcept = default;
    Tokenizer &Tokenizer::operator=(Tokenizer &&) noexcept = default;

    Tokenizer Tokenizer::from_index(const gguf::ModelIndex &index)
    {
        auto impl = std::make_unique<Impl>();
        impl->load_metadata(index);
        return Tokenizer(std::move(impl));
    }

    Tokenizer Tokenizer::from_gguf_file(const std::string &model_path)
    {
        const gguf::ModelIndex index = gguf::load_gguf_index(model_path);
        return from_index(index);
    }

    std::vector<int32_t> Tokenizer::encode(const std::string &text, bool add_special_tokens) const
    {
        if (!impl_)
            throw std::runtime_error("tokenizer is not initialized");
        std::vector<int32_t> out;
        if (add_special_tokens && impl_->add_bos && impl_->bos_id >= 0)
            out.push_back(impl_->bos_id);

        Impl::EncodeScratch scratch;
        size_t pending_start = 0;
        size_t search = 0;
        while (search < text.size())
        {
            const size_t lt = text.find('<', search);
            if (lt == std::string::npos)
                break;
            size_t match_len = 0;
            const int32_t sid = impl_->match_special(text, lt, match_len);
            if (sid >= 0)
            {
                if (lt > pending_start)
                    impl_->encode_normal(text.data() + pending_start, lt - pending_start,
                                         scratch, out);
                out.push_back(sid);
                pending_start = lt + match_len;
                search = pending_start;
            }
            else
            {
                search = lt + 1;
            }
        }
        if (pending_start < text.size())
            impl_->encode_normal(text.data() + pending_start, text.size() - pending_start,
                                 scratch, out);
        return out;
    }

    std::string Tokenizer::decode(const std::vector<int32_t> &ids, bool skip_special_tokens) const
    {
        if (!impl_)
            throw std::runtime_error("tokenizer is not initialized");
        std::string out;
        for (int32_t id : ids)
        {
            if (id < 0 || id >= impl_->vocab_size)
            {
                std::ostringstream msg;
                msg << "token id out of range: " << id << " (vocab_size=" << impl_->vocab_size << ')';
                throw std::runtime_error(msg.str());
            }
            const size_t idx = static_cast<size_t>(id);
            if (impl_->is_special[idx])
            {
                if (!skip_special_tokens)
                    out += impl_->tokens[idx];
                continue;
            }
            const std::string &tok = impl_->tokens[idx];
            for (size_t i = 0; i < tok.size();)
            {
                uint32_t cp = 0;
                const size_t n = next_utf8_cp(tok, i, cp);
                if (cp >= impl_->cp_to_byte.size() || impl_->cp_to_byte[cp] < 0)
                {
                    std::ostringstream msg;
                    msg << "token " << id << " contains non-byte-level codepoint";
                    throw std::runtime_error(msg.str());
                }
                out.push_back(static_cast<char>(impl_->cp_to_byte[cp]));
                i += n;
            }
        }
        return out;
    }

    int32_t Tokenizer::vocab_size() const { return impl_->vocab_size; }
    int32_t Tokenizer::bos_id() const { return impl_->bos_id; }
    int32_t Tokenizer::eos_id() const { return impl_->eos_id; }
    int32_t Tokenizer::eot_id() const { return impl_->eot_id; }
    int32_t Tokenizer::pad_id() const { return impl_->pad_id; }
    bool Tokenizer::add_bos_token() const { return impl_->add_bos; }
    bool Tokenizer::is_special(int32_t id) const
    {
        if (id < 0 || id >= impl_->vocab_size)
            throw std::out_of_range("token id out of range");
        return impl_->is_special[static_cast<size_t>(id)] != 0;
    }
    const std::string &Tokenizer::token_text(int32_t id) const
    {
        if (id < 0 || id >= impl_->vocab_size)
            throw std::out_of_range("token id out of range");
        return impl_->tokens[static_cast<size_t>(id)];
    }

} // namespace lajilao
