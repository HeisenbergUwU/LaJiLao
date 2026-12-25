#include "lajilao/core/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_set>

namespace lajilao::gguf
{
    namespace
    {

        constexpr QuantSpec kQuantSpecs[] = {
            {0, 1, 4, "F32"},
            {1, 1, 2, "F16"},
            {2, 32, 18, "Q4_0"},
            {3, 32, 20, "Q4_1"},
            {6, 32, 22, "Q5_0"},
            {7, 32, 24, "Q5_1"},
            {8, 32, 34, "Q8_0"},
            {9, 32, 36, "Q8_1"},
            {10, 256, 84, "Q2_K"},
            {11, 256, 110, "Q3_K"},
            {12, 256, 144, "Q4_K"},
            {13, 256, 176, "Q5_K"},
            {14, 256, 210, "Q6_K"},
            {15, 256, 292, "Q8_K"},
            {16, 256, 66, "IQ2_XXS"},
            {17, 256, 74, "IQ2_XS"},
            {18, 256, 98, "IQ3_XXS"},
            {19, 256, 50, "IQ1_S"},
            {20, 32, 18, "IQ4_NL"},
            {21, 256, 110, "IQ3_S"},
            {22, 256, 82, "IQ2_S"},
            {23, 256, 136, "IQ4_XS"},
            {24, 1, 1, "I8"},
            {25, 1, 2, "I16"},
            {26, 1, 4, "I32"},
            {27, 1, 8, "I64"},
            {28, 1, 8, "F64"},
            {29, 256, 56, "IQ1_M"},
            {30, 1, 2, "BF16"},
            {34, 256, 54, "TQ1_0"},
            {35, 256, 66, "TQ2_0"},
            {39, 32, 17, "MXFP4"},
            {40, 64, 36, "NVFP4"},
            {41, 128, 18, "Q1_0"},
            {42, 64, 18, "Q2_0"},
            {43, 1, 1, "F8_E4M3"},
        };

        // GGUF metadata value types are contiguous from U8 (0) through F64 (12).
        bool known_kind(uint32_t v) noexcept { return v <= static_cast<uint32_t>(Kind::F64); }

        // GGUF alignment must be a non-zero power of two.
        bool pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

        // Overflow-checked a * b. Returns false and leaves `out` untouched on overflow.
        bool mul_ok(uint64_t a, uint64_t b, uint64_t &out) noexcept
        {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
                return false;
            out = a * b;
            return true;
        }

        // Overflow-checked a + b. Returns false and leaves `out` untouched on overflow.
        bool add_ok(uint64_t a, uint64_t b, uint64_t &out) noexcept
        {
            if (b > std::numeric_limits<uint64_t>::max() - a)
                return false;
            out = a + b;
            return true;
        }

        // Read the low N bytes of a little-endian scalar stored in `raw`.
        template <size_t N>
        uint64_t load_le(const std::array<uint8_t, 8> &raw) noexcept
        {
            uint64_t v = 0;
            for (size_t i = 0; i < N; ++i)
                v |= uint64_t(raw[i]) << (8 * i);
            return v;
        }

        // Concatenate string and numeric arguments into a GGUF parse error message.
        template <typename... Args>
        [[noreturn]] void fail(const Args &...args)
        {
            std::string msg;
            auto add = [&msg](const auto &x)
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::string>)
                {
                    msg += x;
                }
                else if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::string_view>)
                {
                    msg.append(x.data(), x.size());
                }
                else if constexpr (std::is_same_v<std::decay_t<decltype(x)>, const char *> ||
                                   std::is_same_v<std::decay_t<decltype(x)>, char *>)
                {
                    msg += x;
                }
                else
                {
                    msg += std::to_string(x);
                }
            };
            (add(args), ...);
            throw Error(msg);
        }

        // Read-only mmap wrapper (RAII): keeps multi-gigabyte GGUF files out of host heap
        // memory and unmaps the file on destruction. Non-copyable and non-movable.
        class Mapping
        {
        public:
            explicit Mapping(const std::string &path)
            {
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0)
                    fail("cannot open GGUF file: ", path);
                struct stat st{};
                if (::fstat(fd, &st) != 0)
                {
                    ::close(fd);
                    fail("cannot determine GGUF file size: ", path);
                }
                if (st.st_size < 0)
                {
                    ::close(fd);
                    fail("cannot determine GGUF file size: ", path);
                }
                size_ = static_cast<size_t>(st.st_size);
                if (size_ != 0)
                {
                    void *p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (p == MAP_FAILED)
                    {
                        ::close(fd);
                        fail("cannot mmap GGUF file: ", path);
                    }
                    data_ = static_cast<const uint8_t *>(p);
                }
                ::close(fd);
            }
            ~Mapping()
            {
                if (data_)
                    ::munmap(const_cast<uint8_t *>(data_), size_);
            }
            Mapping(const Mapping &) = delete;
            Mapping &operator=(const Mapping &) = delete;
            Mapping(Mapping &&) = delete;
            Mapping &operator=(Mapping &&) = delete;

            const uint8_t *begin() const noexcept { return data_; }
            size_t size() const noexcept { return size_; }

        private:
            const uint8_t *data_ = nullptr;
            size_t size_ = 0;
        };

        // Forward-only cursor over a mapped byte range. All reads are bounds-checked and
        // decode little-endian GGUF values without assuming unaligned host access.
        class Reader
        {
        public:
            Reader(const uint8_t *begin, size_t size) : base_(begin), cur_(begin), end_(begin + size) {}

            size_t pos() const noexcept { return static_cast<size_t>(cur_ - base_); }
            size_t left() const noexcept { return static_cast<size_t>(end_ - cur_); }

            // Return a pointer to `n` bytes and advance, or throw if the file is truncated.
            const uint8_t *grab(size_t n)
            {
                if (n > left())
                    fail("GGUF file is truncated at offset ", pos());
                const uint8_t *q = cur_;
                cur_ += n;
                return q;
            }

            // Decode a little-endian scalar; float/double are reconstructed bit-exactly.
            template <typename T>
            T number()
            {
                const uint8_t *q = grab(sizeof(T));
                uint64_t v = 0;
                for (size_t i = 0; i < sizeof(T); ++i)
                    v |= uint64_t(q[i]) << (8 * i);
                if constexpr (std::is_same_v<T, float>)
                {
                    const uint32_t bits = static_cast<uint32_t>(v);
                    float f;
                    std::memcpy(&f, &bits, sizeof(f));
                    return f;
                }
                else if constexpr (std::is_same_v<T, double>)
                {
                    double d;
                    std::memcpy(&d, &v, sizeof(d));
                    return d;
                }
                else
                {
                    return static_cast<T>(v);
                }
            }

            // Decode a GGUF string: uint64 length prefix followed by raw bytes.
            std::string text()
            {
                const uint64_t len = number<uint64_t>();
                if (len > (1ull << 28))
                    fail("GGUF string too large: ", len);
                if (len > left())
                {
                    fail("GGUF string length ", len, " exceeds remaining file size");
                }
                const uint8_t *q = grab(static_cast<size_t>(len));
                return std::string(reinterpret_cast<const char *>(q), static_cast<size_t>(len));
            }

        private:
            const uint8_t *base_;
            const uint8_t *cur_;
            const uint8_t *end_;
        };

        void read_scalar_raw(Reader &r, Value &v, size_t n)
        {
            const uint8_t *q = r.grab(n);
            std::memcpy(v.raw.data(), q, n);
        }

        Value read_value(Reader &r, Kind kind, int depth = 0)
        {
            if (depth > 8)
                fail("GGUF metadata list nesting too deep");
            Value v;
            v.kind = kind;
            switch (kind)
            {
            case Kind::U8:
            case Kind::I8:
            case Kind::Bool:
                read_scalar_raw(r, v, 1);
                break;
            case Kind::U16:
            case Kind::I16:
                read_scalar_raw(r, v, 2);
                break;
            case Kind::U32:
            case Kind::I32:
            case Kind::F32:
                read_scalar_raw(r, v, 4);
                break;
            case Kind::U64:
            case Kind::I64:
            case Kind::F64:
                read_scalar_raw(r, v, 8);
                break;
            case Kind::Text:
                v.text = r.text();
                break;
            case Kind::List:
            {
                const uint32_t raw = r.number<uint32_t>();
                if (!known_kind(raw))
                    fail("unsupported GGUF metadata element type ", raw);
                const uint64_t n = r.number<uint64_t>();
                if (n > (1ull << 28))
                    fail("GGUF metadata list too large: ", n);
                if (n > r.left())
                    fail("GGUF metadata list count exceeds remaining file size");
                v.item_kind = static_cast<Kind>(raw);
                v.items.reserve(static_cast<size_t>(std::min<uint64_t>(n, 1024)));
                while (v.items.size() < n)
                    v.items.push_back(read_value(r, v.item_kind, depth + 1));
                break;
            }
            }
            return v;
        }

    } // namespace

    std::string_view kind_name(Kind kind) noexcept
    {
        static constexpr std::string_view kNames[] = {
            "U8", "I8", "U16", "I16", "U32", "I32", "F32",
            "BOOL", "TEXT", "LIST", "U64", "I64", "F64"};
        const uint32_t i = static_cast<uint32_t>(kind);
        return i < 13 ? kNames[i] : std::string_view("UNKNOWN");
    }

    bool Value::numeric() const noexcept { return kind != Kind::Text && kind != Kind::List; }

    uint64_t Value::as_u64() const noexcept
    {
        switch (kind)
        {
        case Kind::U8:
            return raw[0];
        case Kind::U16:
            return load_le<2>(raw);
        case Kind::U32:
            return load_le<4>(raw);
        case Kind::U64:
            return load_le<8>(raw);
        case Kind::Bool:
            return raw[0] ? 1 : 0;
        case Kind::I8:
        case Kind::I16:
        case Kind::I32:
        case Kind::I64:
        {
            const int64_t x = as_i64();
            return x >= 0 ? static_cast<uint64_t>(x) : 0;
        }
        case Kind::F32:
        case Kind::F64:
        {
            const double x = as_f64();
            return x >= 0.0 ? static_cast<uint64_t>(x) : 0;
        }
        default:
            return 0;
        }
    }

    int64_t Value::as_i64() const noexcept
    {
        switch (kind)
        {
        case Kind::I8:
            return static_cast<int8_t>(raw[0]);
        case Kind::I16:
            return static_cast<int16_t>(load_le<2>(raw));
        case Kind::I32:
            return static_cast<int32_t>(load_le<4>(raw));
        case Kind::I64:
            return static_cast<int64_t>(load_le<8>(raw));
        case Kind::U8:
        case Kind::U16:
        case Kind::U32:
        case Kind::U64:
        case Kind::Bool:
            return static_cast<int64_t>(as_u64());
        case Kind::F32:
        case Kind::F64:
            return static_cast<int64_t>(as_f64());
        default:
            return 0;
        }
    }

    double Value::as_f64() const noexcept
    {
        switch (kind)
        {
        case Kind::F32:
        {
            const uint32_t bits = static_cast<uint32_t>(load_le<4>(raw));
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        }
        case Kind::F64:
        {
            const uint64_t bits = load_le<8>(raw);
            double d;
            std::memcpy(&d, &bits, sizeof(d));
            return d;
        }
        case Kind::I8:
        case Kind::I16:
        case Kind::I32:
        case Kind::I64:
            return static_cast<double>(as_i64());
        case Kind::U8:
        case Kind::U16:
        case Kind::U32:
        case Kind::U64:
        case Kind::Bool:
            return static_cast<double>(as_u64());
        default:
            return 0.0;
        }
    }

    bool Value::as_bool() const noexcept
    {
        switch (kind)
        {
        case Kind::Bool:
            return raw[0] != 0;
        case Kind::I8:
        case Kind::I16:
        case Kind::I32:
        case Kind::I64:
            return as_i64() != 0;
        case Kind::F32:
        case Kind::F64:
            return as_f64() != 0.0;
        case Kind::Text:
        case Kind::List:
            return false;
        default:
            return as_u64() != 0;
        }
    }

    const Value *ModelIndex::attribute(std::string_view key) const noexcept
    {
        for (const auto &a : attributes)
            if (std::string_view(a.key) == key)
                return &a.value;
        return nullptr;
    }

    const Tensor *ModelIndex::tensor(std::string_view name) const noexcept
    {
        for (const auto &t : tensors)
            if (std::string_view(t.name) == name)
                return &t;
        return nullptr;
    }

    std::optional<uint64_t> ModelIndex::u64(std::string_view key) const noexcept
    {
        const Value *v = attribute(key);
        if (!v || !v->numeric())
            return std::nullopt;
        return v->as_u64();
    }

    std::optional<std::string_view> ModelIndex::text(std::string_view key) const noexcept
    {
        const Value *v = attribute(key);
        if (!v || v->kind != Kind::Text)
            return std::nullopt;
        return std::string_view(v->text);
    }

    const QuantSpec *quant_spec(uint32_t type) noexcept
    {
        for (const auto &spec : kQuantSpecs)
            if (spec.id == type)
                return &spec;
        return nullptr;
    }

    uint32_t quant_block_size(uint32_t type)
    {
        const QuantSpec *s = quant_spec(type);
        if (!s)
            fail("unsupported GGML tensor type ", type);
        return s->block;
    }

    uint32_t quant_block_bytes(uint32_t type)
    {
        const QuantSpec *s = quant_spec(type);
        if (!s)
            fail("unsupported GGML tensor type ", type);
        return s->bytes;
    }

    std::string_view quant_name(uint32_t type) noexcept
    {
        const QuantSpec *s = quant_spec(type);
        return s ? std::string_view(s->name) : std::string_view("UNKNOWN");
    }

    uint64_t tensor_nbytes(uint32_t type, const std::vector<uint64_t> &dims)
    {
        const QuantSpec *s = quant_spec(type);
        if (!s)
            fail("unsupported GGML tensor type ", type);
        if (dims.empty())
            fail("tensor has no dimensions (rank 0)");
        for (uint64_t d : dims)
            if (d == 0)
                fail("invalid tensor dimension 0");
        if (dims[0] % s->block != 0)
        {
            fail("tensor dim[0]=", dims[0], " is not divisible by block size ", s->block,
                 " for type ", s->name);
        }
        uint64_t row = 0, rows = 1, total = 0;
        if (!mul_ok(dims[0] / s->block, s->bytes, row))
            fail("tensor row byte size overflow");
        for (size_t i = 1; i < dims.size(); ++i)
        {
            if (!mul_ok(rows, dims[i], rows))
                fail("tensor element count overflow");
        }
        if (!mul_ok(row, rows, total))
            fail("tensor payload byte size overflow");
        return total;
    }

    ShapeHints describe_shape(const ModelIndex &index)
    {
        ShapeHints h;
        const auto arch = index.text("general.architecture");
        if (!arch || arch->empty())
            return h;
        const std::string pfx(arch->data(), arch->size());
        auto get = [&](const char *suffix)
        { return index.u64(pfx + suffix); };

        const auto block = get(".block_count");
        const auto emb = get(".embedding_length");
        const auto ffn = get(".feed_forward_length");
        const auto heads = get(".attention.head_count");
        const auto kv = get(".attention.head_count_kv");
        const auto ctx = get(".context_length");
        h.has_any = block || emb || ffn || heads || kv || ctx;
        if (h.has_any)
        {
            h.block_count = block.value_or(0);
            h.embedding_length = emb.value_or(0);
            h.feed_forward_length = ffn.value_or(0);
            h.attention_heads = heads.value_or(0);
            h.kv_heads = kv.value_or(0);
            h.context_length = ctx.value_or(0);
            auto positive = [](std::optional<uint64_t> v, const char *name)
            {
                if (v && *v == 0)
                    fail("invalid model shape: ", name, " is 0");
            };
            positive(block, "block_count");
            positive(emb, "embedding_length");
            positive(ffn, "feed_forward_length");
            positive(heads, "attention.head_count");
            positive(kv, "attention.head_count_kv");
            positive(ctx, "context_length");
            if (h.attention_heads && h.kv_heads)
            {
                if (h.kv_heads > h.attention_heads || h.attention_heads % h.kv_heads != 0)
                {
                    fail("invalid model shape: attention_heads=", h.attention_heads,
                         " kv_heads=", h.kv_heads);
                }
            }
        }
        return h;
    }

    ModelIndex load_gguf_index(const uint8_t *data, size_t size, const std::string &path)
    {
        if (size < 24)
            fail("GGUF file is truncated: missing header");
        Reader r(data, size);

        if (std::memcmp(r.grab(4), "GGUF", 4) != 0)
            fail("not a GGUF file (invalid magic): ", path);

        ModelIndex idx;
        idx.file_size = size;
        idx.format_version = r.number<uint32_t>();
        if (idx.format_version != 2 && idx.format_version != 3)
        {
            fail("Unsupported GGUF version ", idx.format_version, " in ", path);
        }
        const uint64_t n_tensors = r.number<uint64_t>();
        const uint64_t n_kv = r.number<uint64_t>();
        if (n_tensors > (1ull << 24) || n_kv > (1ull << 24))
        {
            fail("implausible GGUF header counts: tensors=", n_tensors, " metadata=", n_kv);
        }

        std::unordered_set<std::string> keys, names;
        idx.attributes.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 4096)));
        for (uint64_t k = 0; k < n_kv; ++k)
        {
            Attribute a;
            a.key = r.text();
            if (a.key.empty())
                fail("empty GGUF metadata key");
            if (!keys.insert(a.key).second)
                fail("duplicate GGUF metadata key: ", a.key);
            const uint32_t raw = r.number<uint32_t>();
            if (!known_kind(raw))
                fail("unsupported GGUF metadata type ", raw, " for key ", a.key);
            a.value = read_value(r, static_cast<Kind>(raw));
            if (a.key == "general.alignment")
            {
                if (!a.value.numeric())
                    fail("invalid GGUF alignment: not numeric");
                const uint64_t al = a.value.as_u64();
                if (!pow2(al) || al > (1ull << 20))
                {
                    fail("invalid GGUF alignment: ", al, " (must be a power of two)");
                }
                idx.alignment = al;
            }
            idx.attributes.push_back(std::move(a));
        }

        idx.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 4096)));
        for (uint64_t i = 0; i < n_tensors; ++i)
        {
            Tensor t;
            t.name = r.text();
            if (t.name.empty())
                fail("empty GGUF tensor name");
            if (!names.insert(t.name).second)
                fail("duplicate GGUF tensor name: ", t.name);
            const uint32_t rank = r.number<uint32_t>();
            if (rank == 0 || rank > 8)
                fail("invalid tensor rank ", rank, " for tensor ", t.name);
            t.dims.resize(rank);
            for (auto &d : t.dims)
            {
                d = r.number<uint64_t>();
                if (d == 0)
                    fail("invalid tensor dimension 0 for tensor ", t.name);
            }
            t.type = r.number<uint32_t>();
            t.offset = r.number<uint64_t>();
            if (!quant_spec(t.type))
            {
                fail("unsupported GGML tensor type ", t.type, " for tensor ", t.name);
            }
            if (t.offset % idx.alignment != 0)
            {
                fail("tensor ", t.name, " offset ", t.offset, " is not aligned to ", idx.alignment);
            }
            t.num_elements = 1;
            for (uint64_t d : t.dims)
            {
                if (!mul_ok(t.num_elements, d, t.num_elements))
                {
                    fail("tensor element count overflow for ", t.name);
                }
            }
            try
            {
                t.num_bytes = tensor_nbytes(t.type, t.dims);
            }
            catch (const Error &e)
            {
                fail("tensor ", t.name, ": ", e.what());
            }
            idx.tensors.push_back(std::move(t));
        }

        const uint64_t mask = idx.alignment - 1;
        if (r.pos() > std::numeric_limits<uint64_t>::max() - mask)
        {
            fail("GGUF data section offset overflow");
        }
        idx.payload_offset = (r.pos() + mask) & ~mask;
        if (idx.payload_offset > idx.file_size)
        {
            fail("GGUF data section out of bounds: offset ", idx.payload_offset,
                 " > file size ", idx.file_size);
        }

        const uint64_t avail = idx.file_size - idx.payload_offset;
        struct Span
        {
            uint64_t begin, end;
            const std::string *name;
        };
        std::vector<Span> spans;
        spans.reserve(idx.tensors.size());
        uint64_t params = 0, bytes = 0, quantized = 0, dense = 0;
        for (const auto &t : idx.tensors)
        {
            if (t.offset > avail || t.num_bytes > avail - t.offset)
            {
                fail("tensor ", t.name, " data out of bounds (offset=", t.offset,
                     ", bytes=", t.num_bytes, ", file=", idx.file_size, ")");
            }
            if (!add_ok(params, t.num_elements, params))
                fail("total parameter count overflow");
            if (!add_ok(bytes, t.num_bytes, bytes))
                fail("total tensor byte size overflow");
            const QuantSpec *spec = quant_spec(t.type);
            if (spec && spec->block == 1)
                ++dense;
            else
                ++quantized;
            spans.push_back({t.offset, t.offset + t.num_bytes, &t.name});
        }
        std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b)
                  { return a.begin != b.begin ? a.begin < b.begin : a.end < b.end; });
        for (size_t i = 1; i < spans.size(); ++i)
        {
            if (spans[i].begin < spans[i - 1].end)
            {
                fail("tensor data overlaps: ", *spans[i - 1].name, " and ", *spans[i].name);
            }
        }
        idx.parameter_count = params;
        idx.tensor_bytes = bytes;
        idx.quantized_tensors = quantized;
        idx.dense_tensors = dense;
        return idx;
    }

    ModelIndex load_gguf_index(const std::string &path)
    {
        const Mapping file(path);
        return load_gguf_index(file.begin(), file.size(), path);
    }

} // namespace lajilao::gguf
