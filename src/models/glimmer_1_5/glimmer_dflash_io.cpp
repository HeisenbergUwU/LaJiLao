// Dependency: glimmer_dflash_io.cpp -> glimmer_internal.hpp + core/gguf.hpp
// Consumed by glimmer_dflash.cpp during drafter loading.
// DFlash2 GGUF 解析与配置/张量映射（内部使用）。
// DFlash2 GGUF parsing plus config/tensor-map decoding (internal).
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>



namespace dflash2::gguf
{
    namespace
    {

        constexpr QuantInfo kQuant[] = {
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

        bool known_kind(uint32_t raw) noexcept { return raw <= static_cast<uint32_t>(Kind::F64); }
        bool pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

        uint64_t checked_mul(uint64_t a, uint64_t b, const char *what)
        {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
                throw Error(std::string("GGUF integer overflow while computing ") + what);
            return a * b;
        }

        uint64_t checked_add(uint64_t a, uint64_t b, const char *what)
        {
            if (b > std::numeric_limits<uint64_t>::max() - a)
                throw Error(std::string("GGUF integer overflow while computing ") + what);
            return a + b;
        }

        size_t fixed_scalar_size(Kind k)
        {
            switch (k)
            {
            case Kind::U8:
            case Kind::I8:
            case Kind::Bool:
                return 1;
            case Kind::U16:
            case Kind::I16:
                return 2;
            case Kind::U32:
            case Kind::I32:
            case Kind::F32:
                return 4;
            case Kind::U64:
            case Kind::I64:
            case Kind::F64:
                return 8;
            default:
                return 0;
            }
        }

        uint64_t load_le(const uint8_t *p, size_t n) noexcept
        {
            uint64_t v = 0;
            for (size_t i = 0; i < n; ++i)
                v |= uint64_t(p[i]) << (8 * i);
            return v;
        }

        class Cursor
        {
        public:
            Cursor(const uint8_t *base, size_t size) : base_(base), cur_(base), end_(base + size) {}

            size_t pos() const noexcept { return static_cast<size_t>(cur_ - base_); }
            size_t left() const noexcept { return static_cast<size_t>(end_ - cur_); }

            const uint8_t *grab(size_t n)
            {
                if (n > left())
                    throw Error("GGUF truncated at offset " + std::to_string(pos()) + " (need " +
                                std::to_string(n) + " bytes, " + std::to_string(left()) + " left)");
                const uint8_t *p = cur_;
                cur_ += n;
                return p;
            }

            void skip(size_t n)
            {
                if (n > left())
                    throw Error("GGUF truncated at offset " + std::to_string(pos()) + " (need to skip " +
                                std::to_string(n) + " bytes, " + std::to_string(left()) + " left)");
                cur_ += n;
            }

            uint32_t u32() { return static_cast<uint32_t>(load_le(grab(4), 4)); }
            uint64_t u64() { return load_le(grab(8), 8); }

            std::string text()
            {
                const uint64_t len = u64();
                if (len > (1ull << 30))
                    throw Error("GGUF string too large at offset " + std::to_string(pos()) + ": " + std::to_string(len));
                if (len > left())
                    throw Error("GGUF string length " + std::to_string(len) + " exceeds remaining bytes at offset " +
                                std::to_string(pos()));
                const uint8_t *p = grab(static_cast<size_t>(len));
                return std::string(reinterpret_cast<const char *>(p), static_cast<size_t>(len));
            }

            void skip_text()
            {
                const uint64_t len = u64();
                if (len > left())
                    throw Error("GGUF string length " + std::to_string(len) + " exceeds remaining bytes at offset " +
                                std::to_string(pos()));
                skip(static_cast<size_t>(len));
            }

        private:
            const uint8_t *base_;
            const uint8_t *cur_;
            const uint8_t *end_;
        };

        void skip_unknown_list(Cursor &r, Kind item_kind, uint64_t count, int depth)
        {
            if (depth > 8)
                throw Error("GGUF metadata list nesting too deep");
            if (const size_t sz = fixed_scalar_size(item_kind))
            {
                r.skip(static_cast<size_t>(checked_mul(count, sz, "list size")));
                return;
            }
            if (item_kind == Kind::Text)
            {
                for (uint64_t i = 0; i < count; ++i)
                    r.skip_text();
                return;
            }
            if (item_kind == Kind::List)
            {
                for (uint64_t i = 0; i < count; ++i)
                {
                    const uint32_t raw = r.u32();
                    if (!known_kind(raw))
                        throw Error("unsupported GGUF nested list element type " + std::to_string(raw));
                    const uint64_t n = r.u64();
                    if (n > r.left())
                        throw Error("GGUF nested list count exceeds file size");
                    skip_unknown_list(r, static_cast<Kind>(raw), n, depth + 1);
                }
            }
        }

        bool wants_parsed_list(const std::string &key)
        {
            return key == "dflash.target_layers" || key == "dflash.attention.sliding_window_pattern";
        }

        Value read_value(Cursor &r, Kind kind, const std::string &key, int depth = 0)
        {
            if (depth > 8)
                throw Error("GGUF metadata list nesting too deep for key " + key);
            Value v;
            v.kind = kind;
            switch (kind)
            {
            case Kind::U8:
            case Kind::I8:
            case Kind::Bool:
            case Kind::U16:
            case Kind::I16:
            case Kind::U32:
            case Kind::I32:
            case Kind::U64:
            case Kind::I64:
            case Kind::F32:
            case Kind::F64:
            {
                const size_t n = fixed_scalar_size(kind);
                const uint8_t *p = r.grab(n);
                const uint64_t raw = load_le(p, n);
                v.raw_u64 = raw;
                if (n == 8)
                    v.raw_i64 = static_cast<int64_t>(raw);
                else if (n == 4)
                {
                    int32_t i32 = 0;
                    std::memcpy(&i32, p, 4);
                    v.raw_i64 = i32;
                }
                else if (n == 2)
                {
                    int16_t i16 = 0;
                    std::memcpy(&i16, p, 2);
                    v.raw_i64 = i16;
                }
                else if (n == 1)
                {
                    int8_t i8 = 0;
                    std::memcpy(&i8, p, 1);
                    v.raw_i64 = i8;
                }
                if (kind == Kind::Bool)
                    v.raw_bool = raw != 0;
                else if (kind == Kind::F32)
                {
                    float f = 0.0f;
                    std::memcpy(&f, p, 4);
                    v.raw_f64 = static_cast<double>(f);
                }
                else if (kind == Kind::F64)
                {
                    double d = 0.0;
                    std::memcpy(&d, p, 8);
                    v.raw_f64 = d;
                }
                break;
            }
            case Kind::Text:
                v.text = r.text();
                break;
            case Kind::List:
            {
                const uint32_t raw_item = r.u32();
                if (!known_kind(raw_item))
                    throw Error("unsupported GGUF list element type " + std::to_string(raw_item) +
                                " for key " + key);
                const uint64_t count = r.u64();
                if (count > (1ull << 28))
                    throw Error("implausible GGUF list count " + std::to_string(count) + " for key " + key);
                if (count > r.left())
                    throw Error("GGUF list count exceeds remaining file size for key " + key);
                v.item_kind = static_cast<Kind>(raw_item);
                v.list_count = count;
                if (wants_parsed_list(key) && depth == 0)
                {
                    if (key == "dflash.target_layers")
                    {
                        const size_t item_sz = fixed_scalar_size(v.item_kind);
                        if (item_sz == 0 || v.item_kind == Kind::F32 || v.item_kind == Kind::F64)
                            throw Error("GGUF key " + key + " must be a list of integers");
                        v.ints.resize(static_cast<size_t>(count));
                        for (uint64_t i = 0; i < count; ++i)
                        {
                            Value one = read_value(r, v.item_kind, key, depth + 1);
                            v.ints[static_cast<size_t>(i)] = one.as_i64();
                        }
                    }
                    else
                    {
                        if (v.item_kind != Kind::Bool && v.item_kind != Kind::U8 && v.item_kind != Kind::I32)
                            throw Error("GGUF key " + key + " must be a list of booleans");
                        v.bools.resize(static_cast<size_t>(count));
                        for (uint64_t i = 0; i < count; ++i)
                        {
                            Value one = read_value(r, v.item_kind, key, depth + 1);
                            v.bools[static_cast<size_t>(i)] = one.as_bool() ? 1 : 0;
                        }
                    }
                }
                else
                {
                    skip_unknown_list(r, v.item_kind, count, depth + 1);
                }
                break;
            }
            }
            return v;
        }

        uint64_t align_up(uint64_t v, uint64_t a)
        {
            return (v + a - 1) / a * a;
        }

    } // namespace

    std::string_view quant_name(uint32_t type) noexcept
    {
        const QuantInfo *q = quant_info(type);
        return q ? std::string_view(q->name) : std::string_view("UNKNOWN");
    }

    const QuantInfo *quant_info(uint32_t type) noexcept
    {
        for (const auto &q : kQuant)
            if (q.id == type)
                return &q;
        return nullptr;
    }

    std::string_view kind_name(Kind kind) noexcept
    {
        switch (kind)
        {
        case Kind::U8: return "U8";
        case Kind::I8: return "I8";
        case Kind::U16: return "U16";
        case Kind::I16: return "I16";
        case Kind::U32: return "U32";
        case Kind::I32: return "I32";
        case Kind::F32: return "F32";
        case Kind::Bool: return "BOOL";
        case Kind::Text: return "TEXT";
        case Kind::List: return "LIST";
        case Kind::U64: return "U64";
        case Kind::I64: return "I64";
        case Kind::F64: return "F64";
        }
        return "UNKNOWN";
    }

    bool Value::numeric() const noexcept
    {
        return kind == Kind::U8 || kind == Kind::I8 || kind == Kind::U16 || kind == Kind::I16 ||
               kind == Kind::U32 || kind == Kind::I32 || kind == Kind::U64 || kind == Kind::I64 ||
               kind == Kind::F32 || kind == Kind::F64;
    }

    bool Value::as_bool() const noexcept
    {
        if (kind == Kind::Bool)
            return raw_bool;
        if (kind == Kind::U8 || kind == Kind::U32 || kind == Kind::U64)
            return raw_u64 != 0;
        if (kind == Kind::I32 || kind == Kind::I64)
            return raw_i64 != 0;
        return false;
    }

    int64_t Value::as_i64() const noexcept
    {
        switch (kind)
        {
        case Kind::U8:
        case Kind::U16:
        case Kind::U32:
        case Kind::U64:
            return static_cast<int64_t>(raw_u64);
        case Kind::I8:
        case Kind::I16:
        case Kind::I32:
        case Kind::I64:
            return raw_i64;
        case Kind::Bool:
            return raw_bool ? 1 : 0;
        case Kind::F32:
        case Kind::F64:
            return static_cast<int64_t>(raw_f64);
        default:
            return 0;
        }
    }

    uint64_t Value::as_u64() const noexcept
    {
        if (kind == Kind::I32 || kind == Kind::I64)
            return static_cast<uint64_t>(raw_i64);
        if (kind == Kind::F32 || kind == Kind::F64)
            return static_cast<uint64_t>(raw_f64);
        return raw_u64;
    }

    double Value::as_f64() const noexcept
    {
        if (kind == Kind::F32 || kind == Kind::F64)
            return raw_f64;
        if (kind == Kind::I8 || kind == Kind::I16 || kind == Kind::I32 || kind == Kind::I64)
            return static_cast<double>(raw_i64);
        if (kind == Kind::Bool)
            return raw_bool ? 1.0 : 0.0;
        return static_cast<double>(raw_u64);
    }

    struct Index::Mapping
    {
        const uint8_t *data = nullptr;
        size_t size = 0;

        explicit Mapping(const std::string &path)
        {
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0)
                throw Error("cannot open GGUF file: " + path);
            struct stat st{};
            if (::fstat(fd, &st) != 0)
            {
                const int err = errno;
                ::close(fd);
                throw Error("cannot stat GGUF file: " + path + " (" + std::strerror(err) + ")");
            }
            if (st.st_size <= 0)
            {
                ::close(fd);
                throw Error("GGUF file is empty: " + path);
            }
            size = static_cast<size_t>(st.st_size);
            void *p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (p == MAP_FAILED)
                throw Error("cannot mmap GGUF file: " + path + " (" + std::strerror(errno) + ")");
            data = static_cast<const uint8_t *>(p);
        }

        ~Mapping()
        {
            if (data != nullptr)
                ::munmap(const_cast<uint8_t *>(data), size);
        }
    };

    Index::Index() = default;
    Index::~Index() = default;

    const Value *Index::attribute(const std::string &key) const noexcept
    {
        const auto it = attributes_.find(key);
        return it == attributes_.end() ? nullptr : &it->second;
    }

    const TensorInfo *Index::tensor(const std::string &name) const noexcept
    {
        for (const auto &t : tensors_)
            if (t.name == name)
                return &t;
        return nullptr;
    }

    const uint8_t *Index::tensor_data(const TensorInfo &t) const
    {
        if (!mapping_)
            throw Error("GGUF index has no mapped file");
        if (t.offset > mapping_->size || t.num_bytes > mapping_->size - t.offset)
            throw Error("tensor '" + t.name + "' lies outside mapped GGUF payload");
        return mapping_->data + payload_offset + t.offset;
    }

    Index load_gguf_index(const std::string &path)
    {
        auto info = std::make_shared<Index::Mapping>(path);
        Cursor r(info->data, info->size);

        if (info->size < 24)
            throw Error("GGUF file is truncated (missing 24-byte header): " + path);
        if (std::memcmp(r.grab(4), "GGUF", 4) != 0)
            throw Error("invalid GGUF magic in " + path);

        Index idx;
        idx.path = path;
        idx.mapping_ = info;
        idx.file_size = info->size;
        idx.version = r.u32();
        if (idx.version != 2 && idx.version != 3)
            throw Error("unsupported GGUF version " + std::to_string(idx.version) + " in " + path +
                        " (expected 2 or 3)");
        const uint64_t n_tensors = r.u64();
        const uint64_t n_kv = r.u64();
        if (n_tensors > (1ull << 24) || n_kv > (1ull << 24))
            throw Error("implausible GGUF counts (tensors=" + std::to_string(n_tensors) +
                        ", metadata=" + std::to_string(n_kv) + ") in " + path);

        uint64_t tokenizer_vocab = 0;
        for (uint64_t i = 0; i < n_kv; ++i)
        {
            const std::string key = r.text();
            if (key.empty())
                throw Error("empty GGUF metadata key at record " + std::to_string(i) + " in " + path);
            if (idx.attributes_.count(key) != 0)
                throw Error("duplicate GGUF metadata key '" + key + "' in " + path);
            const uint32_t raw_kind = r.u32();
            if (!known_kind(raw_kind))
                throw Error("unsupported GGUF metadata type " + std::to_string(raw_kind) +
                            " for key '" + key + "' at offset " + std::to_string(r.pos()) + " in " + path);
            Value val = read_value(r, static_cast<Kind>(raw_kind), key);
            if (key == "general.alignment")
            {
                if (!val.numeric())
                    throw Error("GGUF key general.alignment must be numeric");
                const uint64_t al = val.as_u64();
                if (!pow2(al) || al > (1ull << 20))
                    throw Error("invalid GGUF alignment " + std::to_string(al) +
                                " (must be a power of two <= 1 MiB)");
                idx.alignment = al;
            }
            if (key == "tokenizer.ggml.tokens" && val.kind == Kind::List)
                tokenizer_vocab = val.list_count;
            idx.attributes_.emplace(key, std::move(val));
        }
        idx.vocab_size = tokenizer_vocab;

        idx.tensors_.reserve(static_cast<size_t>(n_tensors));
        std::map<std::string, size_t> names;
        for (uint64_t i = 0; i < n_tensors; ++i)
        {
            TensorInfo t;
            t.name = r.text();
            if (t.name.empty())
                throw Error("empty GGUF tensor name at tensor record " + std::to_string(i));
            if (!names.emplace(t.name, static_cast<size_t>(i)).second)
                throw Error("duplicate GGUF tensor name '" + t.name + "' in " + path);
            const uint32_t rank = r.u32();
            if (rank == 0 || rank > 8)
                throw Error("invalid rank " + std::to_string(rank) + " for tensor '" + t.name + "'");
            t.dims.resize(rank);
            for (uint32_t d = 0; d < rank; ++d)
            {
                t.dims[d] = r.u64();
                if (t.dims[d] == 0)
                    throw Error("zero dimension " + std::to_string(d) + " for tensor '" + t.name + "'");
            }
            t.type = r.u32();
            t.offset = r.u64();
            const QuantInfo *q = quant_info(t.type);
            if (!q)
                throw Error("unsupported GGML tensor type " + std::to_string(t.type) +
                            " for tensor '" + t.name + "' in " + path);
            if (t.offset % idx.alignment != 0)
                throw Error("tensor '" + t.name + "' offset " + std::to_string(t.offset) +
                            " is not aligned to " + std::to_string(idx.alignment));
            uint64_t elems = 1;
            for (uint64_t d : t.dims)
                elems = checked_mul(elems, d, "tensor element count");
            if (elems % q->block != 0)
                throw Error("tensor '" + t.name + "' element count " + std::to_string(elems) +
                            " is not a multiple of " + q->name + " block size " + std::to_string(q->block));
            t.num_elements = elems;
            t.num_bytes = checked_mul(elems / q->block, q->bytes, "tensor byte size");
            idx.tensor_bytes = checked_add(idx.tensor_bytes, t.num_bytes, "total tensor bytes");
            idx.tensors_.push_back(std::move(t));
        }

        idx.payload_offset = align_up(static_cast<uint64_t>(r.pos()), idx.alignment);
        if (idx.payload_offset > idx.file_size)
            throw Error("GGUF payload offset " + std::to_string(idx.payload_offset) +
                        " exceeds file size " + std::to_string(idx.file_size));
        const uint64_t payload_bytes = idx.file_size - idx.payload_offset;

        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(idx.tensors_.size());
        for (const auto &t : idx.tensors_)
        {
            const uint64_t end = checked_add(t.offset, t.num_bytes, "tensor end offset");
            if (end > payload_bytes)
                throw Error("tensor '" + t.name + "' payload [" + std::to_string(t.offset) + ", " +
                            std::to_string(end) + ") exceeds payload size " + std::to_string(payload_bytes));
            if (t.num_bytes != 0)
                ranges.emplace_back(t.offset, end);
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
        {
            if (ranges[i].first < ranges[i - 1].second)
                throw Error("overlapping GGUF tensor payload ranges in " + path);
        }
        return idx;
    }

} // namespace dflash2::gguf


namespace dflash2
{
    namespace
    {

        const gguf::Value &require_value(const gguf::Index &idx, const std::string &key)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                throw std::runtime_error("DFlash2 GGUF is missing required metadata key '" + key + "'");
            return *v;
        }

        uint64_t require_u64(const gguf::Index &idx, const std::string &key)
        {
            const gguf::Value &v = require_value(idx, key);
            if (!v.numeric())
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' must be numeric, got " +
                                         std::string(gguf::kind_name(v.kind)));
            const uint64_t out = v.as_u64();
            if (v.as_f64() < 0.0 || (v.kind == gguf::Kind::I32 && v.as_i64() < 0) ||
                (v.kind == gguf::Kind::I64 && v.as_i64() < 0))
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' must be non-negative");
            return out;
        }

        int require_positive_int(const gguf::Index &idx, const std::string &key)
        {
            const uint64_t v = require_u64(idx, key);
            if (v == 0 || v > 0x7fffffffULL)
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' is out of range: " +
                                         std::to_string(v));
            return static_cast<int>(v);
        }

        float optional_f32(const gguf::Index &idx, const std::string &key, float fallback)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                return fallback;
            if (!v->numeric())
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' must be numeric");
            return static_cast<float>(v->as_f64());
        }

        bool optional_bool(const gguf::Index &idx, const std::string &key, bool fallback)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                return fallback;
            if (v->kind != gguf::Kind::Bool)
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' must be BOOL");
            return v->as_bool();
        }

        std::string optional_text(const gguf::Index &idx, const std::string &key, const std::string &fallback)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                return fallback;
            if (v->kind != gguf::Kind::Text)
                throw std::runtime_error("DFlash2 GGUF metadata key '" + key + "' must be TEXT");
            return v->text;
        }

        std::vector<uint64_t> normalized_shape(const gguf::TensorInfo &t)
        {
            std::vector<uint64_t> shape = t.dims;
            while (shape.size() > 1 && shape.back() == 1)
                shape.pop_back();
            return shape;
        }

        std::string shape_string(const std::vector<uint64_t> &shape)
        {
            std::ostringstream os;
            os << '[';
            for (size_t i = 0; i < shape.size(); ++i)
            {
                if (i)
                    os << ',';
                os << shape[i];
            }
            os << ']';
            return os.str();
        }

        void require_tensor(const gguf::Index &idx, const std::string &name, gguf::TensorInfo &out,
                            const std::vector<uint64_t> &expected_shape, bool allow_quant,
                            std::map<std::string, int> &type_counts, size_t &mapped, bool &has_q4k, bool &has_q6k)
        {
            const gguf::TensorInfo *t = idx.tensor(name);
            if (!t)
                throw std::runtime_error("DFlash2 GGUF is missing required tensor '" + name + "'");
            const std::vector<uint64_t> got = normalized_shape(*t);
            if (got != expected_shape)
                throw std::runtime_error("DFlash2 tensor '" + name + "' has shape " + shape_string(got) +
                                         ", expected " + shape_string(expected_shape));
            const uint32_t q = t->type;
            const bool is_f32 = q == 0;
            const bool is_matrix_type = q == 0 || q == 1 || q == 2 || q == 8 || q == 12 || q == 14;
            if (!allow_quant && !is_f32)
                throw std::runtime_error("DFlash2 tensor '" + name + "' must be F32, got " +
                                         std::string(gguf::quant_name(q)) + "(" + std::to_string(q) + ")");
            if (allow_quant && !is_matrix_type)
                throw std::runtime_error("DFlash2 matrix tensor '" + name + "' uses unsupported type " +
                                         std::string(gguf::quant_name(q)) + "(" + std::to_string(q) +
                                         "); supported: F32/F16/Q4_0/Q8_0/Q4_K/Q6_K");
            out = *t;
            type_counts[std::string(gguf::quant_name(q))] += 1;
            mapped += 1;
            if (q == 12)
                has_q4k = true;
            if (q == 14)
                has_q6k = true;
        }

        DFlash2TensorMap parse_map_impl(const gguf::Index &idx, const DFlash2Config &cfg)
        {
            if (cfg.n_layers <= 0)
                throw std::runtime_error("DFlash2 config has invalid n_layers before tensor-map parse");
            DFlash2TensorMap map;
            map.layers.resize(static_cast<size_t>(cfg.n_layers));

            auto req = [&](const std::string &name, gguf::TensorInfo &out,
                           const std::vector<uint64_t> &shape, bool allow_quant)
            {
                require_tensor(idx, name, out, shape, allow_quant, map.type_counts,
                               map.mapped_tensors, map.has_q4_k, map.has_q6_k);
            };

            const uint64_t H = static_cast<uint64_t>(cfg.n_embd);
            const uint64_t H_inp = static_cast<uint64_t>(cfg.n_embd_inp_enc());
            const uint64_t FF = static_cast<uint64_t>(cfg.n_ff);
            const uint64_t R = static_cast<uint64_t>(cfg.selector_rank);
            const uint64_t V = static_cast<uint64_t>(cfg.vocab_size);
            const uint64_t QW = static_cast<uint64_t>(cfg.n_head * cfg.head_dim_k);
            const uint64_t KVW = static_cast<uint64_t>(cfg.n_kv_head * cfg.head_dim_k);
            const uint64_t OW = static_cast<uint64_t>(cfg.n_head * cfg.head_dim_v);
            const uint64_t projected = static_cast<uint64_t>(cfg.conv_projected());

            req("enc.output_norm.weight", map.enc_output_norm, {H}, false);
            req("fc.weight", map.fc, {H_inp, H}, true);
            req("output_norm.weight", map.output_norm, {H}, false);
            req("selector_hidden.weight", map.selector_hidden, {H, R}, true);
            req("selector_predecessor.weight", map.selector_predecessor, {R, V}, true);
            req("selector_successor.weight", map.selector_successor, {R, V}, true);

            for (int l = 0; l < cfg.n_layers; ++l)
            {
                LayerTensorMap &lt = map.layers[static_cast<size_t>(l)];
                const std::string p = "blk." + std::to_string(l) + ".";
                req(p + "attn_norm.weight", lt.attn_norm, {H}, false);
                req(p + "attn_conv_base", lt.attn_conv_base,
                    {H, static_cast<uint64_t>(cfg.conv_kernel_size), 2}, false);
                req(p + "attn_conv_proj.weight", lt.attn_conv_proj, {H, projected}, true);
                req(p + "attn_q.weight", lt.attn_q, {H, QW}, true);
                req(p + "attn_k.weight", lt.attn_k, {H, KVW}, true);
                req(p + "attn_v.weight", lt.attn_v, {H, static_cast<uint64_t>(cfg.n_kv_head * cfg.head_dim_v)}, true);
                req(p + "attn_output.weight", lt.attn_output, {OW, H}, true);
                req(p + "attn_q_norm.weight", lt.attn_q_norm, {static_cast<uint64_t>(cfg.head_dim_k)}, false);
                req(p + "attn_k_norm.weight", lt.attn_k_norm, {static_cast<uint64_t>(cfg.head_dim_k)}, false);
                req(p + "ffn_norm.weight", lt.ffn_norm, {H}, false);
                req(p + "ffn_conv_base", lt.ffn_conv_base,
                    {H, static_cast<uint64_t>(cfg.conv_kernel_size), 2}, false);
                req(p + "ffn_conv_proj.weight", lt.ffn_conv_proj, {H, projected}, true);
                req(p + "ffn_gate.weight", lt.ffn_gate, {H, FF}, true);
                req(p + "ffn_up.weight", lt.ffn_up, {H, FF}, true);
                req(p + "ffn_down.weight", lt.ffn_down, {FF, H}, true);
            }

            if (map.mapped_tensors != idx.tensors().size())
            {
                std::set<std::string> expected;
                auto add = [&](const std::string &n) { expected.insert(n); };
                add("enc.output_norm.weight");
                add("fc.weight");
                add("output_norm.weight");
                add("selector_hidden.weight");
                add("selector_predecessor.weight");
                add("selector_successor.weight");
                for (int l = 0; l < cfg.n_layers; ++l)
                {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    for (const char *s : {"attn_norm.weight", "attn_conv_base", "attn_conv_proj.weight",
                                          "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                          "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                          "ffn_norm.weight", "ffn_conv_base", "ffn_conv_proj.weight",
                                          "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
                        add(p + s);
                }
                std::string extra;
                for (const auto &t : idx.tensors())
                    if (!expected.count(t.name))
                        extra += (extra.empty() ? "'" : ", '") + t.name + "'";
                throw std::runtime_error("DFlash2 GGUF has " + std::to_string(idx.tensors().size() - map.mapped_tensors) +
                                         " unaccounted tensor(s): " + extra);
            }
            return map;
        }

    } // namespace

    DFlash2Config parse_dflash2_config(const gguf::Index &index)
    {
        DFlash2Config cfg;
        cfg.architecture = optional_text(index, "general.architecture", "");
        if (cfg.architecture != "dflash")
            throw std::runtime_error("unsupported GGUF architecture '" +
                                     (cfg.architecture.empty() ? std::string("<missing>") : cfg.architecture) +
                                     "', expected 'dflash'");
        cfg.name = optional_text(index, "general.name", "");
        cfg.n_layers = require_positive_int(index, "dflash.block_count");
        cfg.n_embd = require_positive_int(index, "dflash.embedding_length");
        cfg.n_ff = require_positive_int(index, "dflash.feed_forward_length");
        cfg.n_head = require_positive_int(index, "dflash.attention.head_count");
        cfg.n_kv_head = require_positive_int(index, "dflash.attention.head_count_kv");
        cfg.head_dim_k = require_positive_int(index, "dflash.attention.key_length");
        cfg.head_dim_v = require_positive_int(index, "dflash.attention.value_length");
        cfg.context_length = require_positive_int(index, "dflash.context_length");
        cfg.block_size = require_positive_int(index, "dflash.block_size");
        cfg.sliding_window = require_positive_int(index, "dflash.attention.sliding_window");
        cfg.conv_kernel_size = require_positive_int(index, "dflash.conv_kernel_size");
        cfg.conv_group_size = require_positive_int(index, "dflash.conv_group_size");
        cfg.selector_rank = require_positive_int(index, "dflash.selector_rank");
        cfg.selector_top_k = require_positive_int(index, "dflash.selector_top_k");
        cfg.attention_causal = optional_bool(index, "dflash.attention.causal", false);
        cfg.rope_freq_base = optional_f32(index, "dflash.rope.freq_base", 10000.0f);
        cfg.rms_eps = optional_f32(index, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg.logit_scale = optional_f32(index, "dflash.logit_scale", 1.0f);
        cfg.final_logit_softcapping = optional_f32(index, "dflash.final_logit_softcapping", 0.0f);
        cfg.softcap_after_correction = optional_bool(index, "dflash.selector_softcap_after_correction", false);

        const gguf::Value *tl = index.attribute("dflash.target_layers");
        if (!tl)
            throw std::runtime_error("DFlash2 GGUF is missing required metadata key 'dflash.target_layers'");
        if (tl->kind != gguf::Kind::List || tl->ints.empty())
            throw std::runtime_error("DFlash2 metadata key 'dflash.target_layers' must be a non-empty integer list");
        for (int64_t id : tl->ints)
        {
            if (id < 0 || id > 0x7fffffffLL)
                throw std::runtime_error("DFlash2 metadata key 'dflash.target_layers' has invalid entry " +
                                         std::to_string(id));
            cfg.target_layers.push_back(static_cast<int>(id));
        }

        if (const gguf::Value *pat = index.attribute("dflash.attention.sliding_window_pattern"))
        {
            if (pat->kind != gguf::Kind::List || pat->bools.size() != static_cast<size_t>(cfg.n_layers))
                throw std::runtime_error("DFlash2 metadata key 'dflash.attention.sliding_window_pattern' must have " +
                                         std::to_string(cfg.n_layers) + " BOOL entries");
            cfg.sliding_window_pattern.resize(pat->bools.size());
            for (size_t i = 0; i < pat->bools.size(); ++i)
                cfg.sliding_window_pattern[i] = pat->bools[i] != 0;
        }

        if (cfg.n_embd % cfg.conv_group_size != 0)
            throw std::runtime_error("DFlash2 n_embd=" + std::to_string(cfg.n_embd) +
                                     " is not divisible by conv_group_size=" + std::to_string(cfg.conv_group_size));
        if (cfg.conv_kernel_size != 2)
            throw std::runtime_error("DFlash2 prototype supports conv_kernel_size=2 only, got " +
                                     std::to_string(cfg.conv_kernel_size));
        if (cfg.n_head % cfg.n_kv_head != 0)
            throw std::runtime_error("DFlash2 head_count=" + std::to_string(cfg.n_head) +
                                     " is not divisible by head_count_kv=" + std::to_string(cfg.n_kv_head));
        if (cfg.head_dim_k != cfg.head_dim_v)
            throw std::runtime_error("DFlash2 key_length=" + std::to_string(cfg.head_dim_k) +
                                     " must equal value_length=" + std::to_string(cfg.head_dim_v));
        if (cfg.selector_top_k > 32)
            throw std::runtime_error("DFlash2 selector_top_k=" + std::to_string(cfg.selector_top_k) +
                                     " exceeds prototype limit 32");
        if (cfg.n_embd < cfg.selector_top_k * (cfg.selector_top_k + 1))
            throw std::runtime_error("DFlash2 hidden size " + std::to_string(cfg.n_embd) +
                                     " is too small for selector lattice row " +
                                     std::to_string(cfg.selector_top_k * (cfg.selector_top_k + 1)));
        if (cfg.block_size < 2)
            throw std::runtime_error("DFlash2 block_size must be at least 2, got " + std::to_string(cfg.block_size));
        if (cfg.attention_causal)
            throw std::runtime_error("DFlash2 requires non-causal attention (dflash.attention.causal=false), got true");
        if (cfg.sliding_window > cfg.context_length)
            throw std::runtime_error("DFlash2 sliding_window=" + std::to_string(cfg.sliding_window) +
                                     " exceeds context_length=" + std::to_string(cfg.context_length));

        // Selector tables carry n_vocab rows as their second ggml dimension.
        uint64_t vocab = index.vocab_size;
        if (vocab == 0)
        {
            if (const gguf::TensorInfo *succ = index.tensor("selector_successor.weight"))
                if (succ->dims.size() >= 2)
                    vocab = succ->dims[1];
        }
        if (vocab == 0)
            throw std::runtime_error("cannot determine DFlash2 vocabulary size from tokenizer or selector tables");
        if (const gguf::TensorInfo *succ = index.tensor("selector_successor.weight"))
            if (succ->dims.size() >= 2 && index.vocab_size != 0 && succ->dims[1] != index.vocab_size)
                throw std::runtime_error("selector_successor.weight vocab dimension " +
                                         std::to_string(succ->dims[1]) + " disagrees with tokenizer.ggml.tokens length " +
                                         std::to_string(index.vocab_size));
        cfg.vocab_size = static_cast<int>(vocab);
        if (const gguf::Value *mask = index.attribute("tokenizer.ggml.mask_token_id"))
        {
            if (!mask->numeric())
                throw std::runtime_error("tokenizer.ggml.mask_token_id must be numeric");
            const int64_t id = mask->as_i64();
            if (id < 0 || id >= cfg.vocab_size)
                throw std::runtime_error("tokenizer.ggml.mask_token_id=" + std::to_string(id) +
                                         " is outside vocabulary [0," + std::to_string(cfg.vocab_size) + ")");
            cfg.mask_token_id = static_cast<int>(id);
        }
        else
        {
            // Strata's Muse-Glimmer DFlash2 default if metadata is absent.
            cfg.mask_token_id = cfg.vocab_size > 201818 ? 201818 : cfg.vocab_size - 1;
        }
        return cfg;
    }

    DFlash2TensorMap parse_dflash2_tensor_map(const gguf::Index &index, const DFlash2Config &cfg)
    {
        return parse_map_impl(index, cfg);
    }

    DFlash2ModelIndex load_dflash2_model_index(const std::string &path)
    {
        DFlash2ModelIndex out;
        out.gguf = gguf::load_gguf_index(path);
        out.config = parse_dflash2_config(out.gguf);
        out.tensors = parse_dflash2_tensor_map(out.gguf, out.config);
        return out;
    }

} // namespace dflash2