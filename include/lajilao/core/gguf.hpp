#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace lajilao::gguf
{

    // Raised when a GGUF file is malformed, truncated, or uses unsupported features.
    class Error : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    // Wire values match the GGUF specification type ids.
    enum class Kind : uint32_t
    {
        U8 = 0,
        I8 = 1,
        U16 = 2,
        I16 = 3,
        U32 = 4,
        I32 = 5,
        F32 = 6,
        Bool = 7,
        Text = 8,
        List = 9,
        U64 = 10,
        I64 = 11,
        F64 = 12,
    };

    std::string_view kind_name(Kind kind) noexcept;

    // Raw little-endian payload for scalars, text for strings, items for lists.
    struct Value
    {
        Kind kind = Kind::U32;
        Kind item_kind = Kind::U32;
        std::array<uint8_t, 8> raw{};
        std::string text;
        std::vector<Value> items;

        bool numeric() const noexcept;
        uint64_t as_u64() const noexcept;
        int64_t as_i64() const noexcept;
        double as_f64() const noexcept;
        bool as_bool() const noexcept;
    };

    struct Attribute
    {
        std::string key;
        Value value;
    };

    struct Tensor
    {
        std::string name;
        std::vector<uint64_t> dims; // dims[0] is the innermost/row dimension.
        uint32_t type = 0;          // ggml quantization type id.
        uint64_t offset = 0;        // Relative to payload_offset.
        uint64_t num_elements = 0;
        uint64_t num_bytes = 0;
    };

    // Fully validated, payload-free view of a GGUF model file.
    struct ModelIndex
    {
        uint32_t format_version = 0;
        uint64_t alignment = 32;
        uint64_t payload_offset = 0;
        uint64_t file_size = 0;
        std::vector<Attribute> attributes;
        std::vector<Tensor> tensors;
        uint64_t parameter_count = 0;
        uint64_t tensor_bytes = 0;
        uint64_t quantized_tensors = 0;
        uint64_t dense_tensors = 0;

        const Value *attribute(std::string_view key) const noexcept;
        const Tensor *tensor(std::string_view name) const noexcept;
        std::optional<uint64_t> u64(std::string_view key) const noexcept;
        std::optional<std::string_view> text(std::string_view key) const noexcept;
    };

    struct QuantSpec
    {
        uint32_t id;
        uint32_t block;
        uint32_t bytes;
        const char *name;
    };

    const QuantSpec *quant_spec(uint32_t type) noexcept;
    uint32_t quant_block_size(uint32_t type);
    uint32_t quant_block_bytes(uint32_t type);
    std::string_view quant_name(uint32_t type) noexcept;
    uint64_t tensor_nbytes(uint32_t type, const std::vector<uint64_t> &dims);

    // Common architecture hyperparameters extracted from "<arch>.*" keys.
    struct ShapeHints
    {
        bool has_any = false;
        uint64_t block_count = 0;
        uint64_t embedding_length = 0;
        uint64_t feed_forward_length = 0;
        uint64_t attention_heads = 0;
        uint64_t kv_heads = 0;
        uint64_t context_length = 0;
    };

    // Throws Error("invalid model shape: ...") on zero or inconsistent hyperparameters.
    ShapeHints describe_shape(const ModelIndex &index);

    // Validates header, metadata, tensor names/shapes/types/alignment/bounds/overlap.
    // Tensor payload bytes are memory-mapped but not read into host heap memory.
    ModelIndex load_gguf_index(const std::string &path);

    // Parses an already-mapped GGUF buffer without reopening the file.
    ModelIndex load_gguf_index(const uint8_t *data, size_t size, const std::string &path);

} // namespace lajilao::gguf
