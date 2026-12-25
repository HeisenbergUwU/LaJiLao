#include "lajilao/core/gguf.hpp"

namespace gg = lajilao::gguf;

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace
{

    using Bytes = std::vector<uint8_t>;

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

#define CHECK_EQ(a, b)                                                         \
    do                                                                         \
    {                                                                          \
        ++g_checks;                                                            \
        const auto _a = (a);                                                   \
        const auto _b = (b);                                                   \
        if (!(_a == _b))                                                       \
        {                                                                      \
            ++g_failures;                                                      \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #a     \
                      << " == " #b << " (got " << _a << " vs " << _b << ")\n"; \
        }                                                                      \
    } while (0)

#define CHECK_THROW_MSG(expr, needle)                                           \
    do                                                                          \
    {                                                                           \
        ++g_checks;                                                             \
        bool thrown = false;                                                    \
        try                                                                     \
        {                                                                       \
            (void)(expr);                                                       \
        }                                                                       \
        catch (const std::exception &e)                                         \
        {                                                                       \
            thrown = true;                                                      \
            if (std::string(e.what()).find(needle) == std::string::npos)        \
            {                                                                   \
                ++g_failures;                                                   \
                std::cerr << "FAIL " << __FILE__ << ":" << __LINE__             \
                          << ": message '" << e.what() << "' lacks '" << needle \
                          << "'\n";                                             \
            }                                                                   \
        }                                                                       \
        if (!thrown)                                                            \
        {                                                                       \
            ++g_failures;                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                 \
                      << ": no exception for " #expr "\n";                      \
        }                                                                       \
    } while (0)

    class TempFile
    {
    public:
        explicit TempFile(const Bytes &bytes)
        {
            static int counter = 0;
            std::filesystem::create_directories("/tmp/opencode");
            path_ = "/tmp/opencode/lajilao_gguf_test_" +
                    std::to_string(static_cast<long>(::getpid())) + "_" +
                    std::to_string(counter++) + ".gguf";
            std::ofstream out(path_, std::ios::binary);
            out.write(reinterpret_cast<const char *>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            out.close();
        }
        ~TempFile()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        const std::string &path() const { return path_; }

    private:
        std::string path_;
    };

    struct Builder
    {
        Bytes b;

        void raw(const void *p, size_t n)
        {
            const auto *c = static_cast<const uint8_t *>(p);
            b.insert(b.end(), c, c + n);
        }
        template <typename T>
        void pod(T v)
        {
            raw(&v, sizeof(T));
        }
        void u8(uint8_t v) { pod(v); }
        void i8(int8_t v) { pod(v); }
        void u16(uint16_t v) { pod(v); }
        void i16(int16_t v) { pod(v); }
        void u32(uint32_t v) { pod(v); }
        void i32(int32_t v) { pod(v); }
        void u64(uint64_t v) { pod(v); }
        void i64(int64_t v) { pod(v); }
        void f32(float v) { pod(v); }
        void f64(double v) { pod(v); }
        void str(const std::string &s)
        {
            u64(s.size());
            raw(s.data(), s.size());
        }
        void key(const std::string &k, uint32_t type)
        {
            str(k);
            u32(type);
        }
        void pad(size_t alignment)
        {
            while (b.size() % alignment != 0)
                b.push_back(0);
        }
        void write(const std::string &path) const
        {
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(b.data()),
                      static_cast<std::streamsize>(b.size()));
        }
    };

    void header(Builder &b, uint32_t version, uint64_t n_tensors, uint64_t n_kv)
    {
        b.raw("GGUF", 4);
        b.u32(version);
        b.u64(n_tensors);
        b.u64(n_kv);
    }

    void tensor_info(Builder &b, const std::string &name, const std::vector<uint64_t> &dims,
                     uint32_t type, uint64_t offset)
    {
        b.str(name);
        b.u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims)
            b.u64(d);
        b.u32(type);
        b.u64(offset);
    }

    Builder make_valid_builder()
    {
        Builder b;
        header(b, 3, 3, 7);

        // general.alignment = 64
        b.key("general.alignment", 4);
        b.u32(64);
        b.key("general.architecture", 8);
        b.str("muse-glimmer");
        b.key("general.name", 8);
        b.str("bb-test");
        b.key("test.u32", 4);
        b.u32(42);
        b.key("test.i32", 5);
        b.i32(-7);
        b.key("test.f32", 6);
        b.f32(1.5f);
        b.key("test.bool", 7);
        b.u8(1);

        // Tensor directory.
        tensor_info(b, "token_embd.weight", {256, 4}, 12, 0);   // Q4_K
        tensor_info(b, "blk.0.attn_q.weight", {64, 2}, 1, 640); // F16
        tensor_info(b, "output_norm.weight", {64}, 0, 896);     // F32

        b.pad(64);
        // Data section: 576 + 64 padding + 256 + 256 = 1152 bytes.
        Bytes data(1152, 0xAB);
        b.raw(data.data(), data.size());
        return b;
    }

    void test_valid_file()
    {
        Builder b = make_valid_builder();
        TempFile f(b.b);
        const gg::ModelIndex g = gg::load_gguf_index(f.path());

        CHECK_EQ(g.format_version, 3u);
        CHECK_EQ(g.alignment, 64u);
        CHECK_EQ(g.file_size, static_cast<uint64_t>(b.b.size()));
        CHECK_EQ(g.payload_offset % 64, 0u);
        CHECK_EQ(g.attributes.size(), 7u);
        CHECK_EQ(g.tensors.size(), 3u);

        const auto *arch = g.attribute("general.architecture");
        CHECK(arch != nullptr);
        CHECK_EQ(static_cast<uint32_t>(arch->kind), static_cast<uint32_t>(gg::Kind::Text));
        CHECK_EQ(arch->text, std::string("muse-glimmer"));

        const auto *u32v = g.attribute("test.u32");
        CHECK(u32v != nullptr);
        CHECK_EQ(u32v->as_u64(), 42u);
        CHECK_EQ(g.attribute("test.i32")->as_i64(), -7);

        const auto *fv = g.attribute("test.f32");
        CHECK(fv != nullptr);
        CHECK(std::fabs(fv->as_f64() - 1.5) < 1e-6);
        const auto *bv = g.attribute("test.bool");
        CHECK(bv != nullptr);
        CHECK(bv->as_bool());

        const auto *t0 = g.tensor("token_embd.weight");
        CHECK(t0 != nullptr);
        CHECK_EQ(t0->dims.size(), 2u);
        CHECK_EQ(t0->dims[0], 256u);
        CHECK_EQ(t0->dims[1], 4u);
        CHECK_EQ(t0->type, 12u);
        CHECK_EQ(t0->offset, 0u);
        CHECK_EQ(t0->num_elements, 1024u);
        CHECK_EQ(t0->num_bytes, 576u);
        CHECK_EQ(std::string(gg::quant_name(t0->type)), std::string("Q4_K"));

        const auto *t1 = g.tensor("blk.0.attn_q.weight");
        CHECK(t1 != nullptr);
        CHECK_EQ(t1->num_elements, 128u);
        CHECK_EQ(t1->num_bytes, 256u);

        const auto *t2 = g.tensor("output_norm.weight");
        CHECK(t2 != nullptr);
        CHECK_EQ(t2->num_elements, 64u);
        CHECK_EQ(t2->num_bytes, 256u);

        CHECK_EQ(g.parameter_count, 1024u + 128u + 64u);
        CHECK_EQ(g.tensor_bytes, 576u + 256u + 256u);
        CHECK(g.tensor("missing") == nullptr);
        CHECK(g.attribute("missing") == nullptr);
    }

    void test_all_scalar_and_array_metadata()
    {
        Builder b;
        header(b, 2, 0, 12);
        b.key("k.u8", 0);
        b.u8(200);
        b.key("k.i8", 1);
        b.i8(-100);
        b.key("k.u16", 2);
        b.u16(60000);
        b.key("k.i16", 3);
        b.i16(-30000);
        b.key("k.u32", 4);
        b.u32(4000000000u);
        b.key("k.i32", 5);
        b.i32(-2000000000);
        b.key("k.f32", 6);
        b.f32(2.25f);
        b.key("k.bool", 7);
        b.u8(0);
        b.key("k.str", 8);
        b.str("hello");
        b.key("k.u64", 10);
        b.u64(1ull << 40);
        b.key("k.i64", 11);
        b.i64(-(1ll << 40));
        b.key("k.f64", 12);
        b.f64(3.125);
        b.pad(32);

        TempFile f(b.b);
        const gg::ModelIndex g = gg::load_gguf_index(f.path());
        CHECK_EQ(g.attribute("k.u8")->as_u64(), 200u);
        CHECK_EQ(g.attribute("k.i8")->as_i64(), -100);
        CHECK_EQ(g.attribute("k.u16")->as_u64(), 60000u);
        CHECK_EQ(g.attribute("k.i16")->as_i64(), -30000);
        CHECK_EQ(g.attribute("k.u32")->as_u64(), 4000000000u);
        CHECK_EQ(g.attribute("k.i32")->as_i64(), -2000000000);
        CHECK(std::fabs(g.attribute("k.f32")->as_f64() - 2.25) < 1e-6);
        CHECK(!g.attribute("k.bool")->as_bool());
        CHECK_EQ(g.attribute("k.str")->text, std::string("hello"));
        CHECK_EQ(g.attribute("k.u64")->as_u64(), 1ull << 40);
        CHECK_EQ(g.attribute("k.i64")->as_i64(), -(1ll << 40));
        CHECK(std::fabs(g.attribute("k.f64")->as_f64() - 3.125) < 1e-9);

        // Arrays: array<string> and array<u32>.
        Builder a;
        header(a, 3, 0, 2);
        a.key("arr.str", 9);
        a.u32(8);
        a.u64(2);
        a.str("a");
        a.str("bb");
        a.key("arr.u32", 9);
        a.u32(4);
        a.u64(3);
        a.u32(1);
        a.u32(2);
        a.u32(3);
        a.pad(32);
        TempFile fa(a.b);
        const gg::ModelIndex ga = gg::load_gguf_index(fa.path());
        const auto *vs = ga.attribute("arr.str");
        CHECK(vs != nullptr);
        CHECK_EQ(static_cast<uint32_t>(vs->kind), static_cast<uint32_t>(gg::Kind::List));
        CHECK_EQ(static_cast<uint32_t>(vs->item_kind), static_cast<uint32_t>(gg::Kind::Text));
        CHECK_EQ(vs->items.size(), 2u);
        CHECK_EQ(vs->items[0].text, std::string("a"));
        CHECK_EQ(vs->items[1].text, std::string("bb"));
        const auto *vu = ga.attribute("arr.u32");
        CHECK_EQ(vu->items.size(), 3u);
        CHECK_EQ(vu->items[2].as_u64(), 3u);
    }

    void test_rejects_bad_magic_and_version()
    {
        {
            Builder b = make_valid_builder();
            b.b[0] = 'X';
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "magic");
        }
        {
            Builder b = make_valid_builder();
            b.b[4] = 1;
            b.b[5] = 0;
            b.b[6] = 0;
            b.b[7] = 0;
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "version");
        }
        {
            Builder b = make_valid_builder();
            b.b[4] = 4;
            b.b[5] = 0;
            b.b[6] = 0;
            b.b[7] = 0;
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "version");
        }
        {
            Builder b = make_valid_builder();
            b.b[4] = 1;
            b.b[5] = 0;
            b.b[6] = 0;
            b.b[7] = 0;
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "Unsupported GGUF version");
        }
    }

    void test_rejects_nonexistent_file()
    {
        CHECK_THROW_MSG(gg::load_gguf_index("/tmp/opencode/does-not-exist-bb.gguf"),
                        "open");
    }

    void test_rejects_truncation()
    {
        {
            Builder b = make_valid_builder();
            b.b.resize(10);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "truncated");
        }
        {
            Builder b = make_valid_builder();
            b.b.resize(b.b.size() - 1);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "out of bounds");
        }
    }

    void test_rejects_bad_string_and_counts()
    {
        {
            Builder b;
            header(b, 3, 0, 1);
            b.u64(1ull << 30); // key length beyond file
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "string");
        }
        {
            Builder b;
            header(b, 3, 1, 0);
            b.str("");
            b.u32(1);
            b.u64(64);
            b.u32(1);
            b.u64(0);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "empty");
        }
        {
            Builder b;
            header(b, 3, 0, 1);
            b.str("badtype");
            b.u32(99);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "type");
        }
        {
            Builder b;
            header(b, 3, 0, 2);
            b.key("dup", 4);
            b.u32(1);
            b.key("dup", 4);
            b.u32(2);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "duplicate");
        }
    }

    void test_rejects_bad_alignment()
    {
        Builder b;
        header(b, 3, 0, 1);
        b.key("general.alignment", 4);
        b.u32(48); // not a power of two
        TempFile f(b.b);
        CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "alignment");
    }

    void test_rejects_bad_tensors()
    {
        // Duplicate tensor name.
        {
            Builder b;
            header(b, 3, 2, 0);
            tensor_info(b, "w", {4}, 0, 0);
            tensor_info(b, "w", {4}, 0, 16);
            b.pad(32);
            Bytes d(64, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "duplicate");
        }
        // Unknown quant type.
        {
            Builder b;
            header(b, 3, 1, 0);
            tensor_info(b, "w", {4}, 999, 0);
            b.pad(32);
            Bytes d(64, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "type");
        }
        // Zero dimension.
        {
            Builder b;
            header(b, 3, 1, 0);
            tensor_info(b, "w", {4, 0}, 0, 0);
            b.pad(32);
            Bytes d(64, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "dimension");
        }
        // Q4_K requires dim0 divisible by 256 and offset aligned.
        {
            Builder b;
            header(b, 3, 1, 0);
            tensor_info(b, "w", {128}, 12, 0);
            b.pad(32);
            Bytes d(1024, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "divisible");
        }
        {
            Builder b;
            header(b, 3, 2, 0);
            tensor_info(b, "a", {4}, 0, 0);
            tensor_info(b, "b", {4}, 0, 3); // not 32-byte aligned
            b.pad(32);
            Bytes d(128, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "aligned");
        }
        // Overlapping tensors.
        {
            Builder b;
            header(b, 3, 2, 0);
            tensor_info(b, "a", {4}, 0, 0);
            tensor_info(b, "b", {4}, 0, 32); // F32 is 16 bytes; a spans 0..16; b at 32 fine
            // make overlapping instead: a 16 bytes, b at 8 -> misaligned; use alignment 8.
            b.b.clear();
            header(b, 3, 2, 1);
            b.key("general.alignment", 4);
            b.u32(8);
            tensor_info(b, "a", {4}, 0, 0); // 0..16
            tensor_info(b, "b", {4}, 0, 8); // 8..24 -> overlaps
            b.pad(8);
            Bytes d(64, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "overlap");
        }
        // Data section beyond file.
        {
            Builder b;
            header(b, 3, 1, 0);
            tensor_info(b, "a", {4}, 0, 0);
            b.pad(32);
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "out of bounds");
        }
        // Rank zero.
        {
            Builder b;
            header(b, 3, 1, 0);
            tensor_info(b, "a", {}, 0, 0);
            b.pad(32);
            Bytes d(64, 0);
            b.raw(d.data(), d.size());
            TempFile f(b.b);
            CHECK_THROW_MSG(gg::load_gguf_index(f.path()), "rank");
        }
    }

    void test_byte_size_and_type_utils()
    {
        CHECK_EQ(gg::quant_block_size(0), 1u);
        CHECK_EQ(gg::quant_block_bytes(0), 4u);
        CHECK_EQ(gg::quant_block_size(12), 256u);
        CHECK_EQ(gg::quant_block_bytes(12), 144u);
        CHECK(std::string(gg::quant_name(12)) == "Q4_K");
        CHECK(std::string(gg::quant_name(999)) == "UNKNOWN");

        CHECK_EQ(gg::tensor_nbytes(12, {256, 4}), 576u);
        CHECK_EQ(gg::tensor_nbytes(1, {64, 2}), 256u);
        CHECK_EQ(gg::tensor_nbytes(0, {64}), 256u);
        CHECK_THROW_MSG(gg::tensor_nbytes(12, {128}), "divisible");
        CHECK_THROW_MSG(gg::tensor_nbytes(999, {4}), "type");
    }

    void test_shape_hints()
    {
        Builder b;
        header(b, 3, 0, 7);
        b.key("general.architecture", 8);
        b.str("muse-glimmer");
        b.key("muse-glimmer.block_count", 4);
        b.u32(52);
        b.key("muse-glimmer.embedding_length", 4);
        b.u32(6656);
        b.key("muse-glimmer.feed_forward_length", 4);
        b.u32(19968);
        b.key("muse-glimmer.attention.head_count", 4);
        b.u32(32);
        b.key("muse-glimmer.attention.head_count_kv", 4);
        b.u32(2);
        b.key("muse-glimmer.context_length", 4);
        b.u32(1048576);
        b.pad(32);
        TempFile f(b.b);
        const gg::ModelIndex g = gg::load_gguf_index(f.path());
        const gg::ShapeHints sh = gg::describe_shape(g);
        CHECK(sh.has_any);
        CHECK_EQ(sh.block_count, 52u);
        CHECK_EQ(sh.embedding_length, 6656u);
        CHECK_EQ(sh.feed_forward_length, 19968u);
        CHECK_EQ(sh.attention_heads, 32u);
        CHECK_EQ(sh.kv_heads, 2u);
        CHECK_EQ(sh.context_length, 1048576u);

        Builder bad;
        header(bad, 3, 0, 4);
        bad.key("general.architecture", 8);
        bad.str("muse-glimmer");
        bad.key("muse-glimmer.attention.head_count", 4);
        bad.u32(8);
        bad.key("muse-glimmer.attention.head_count_kv", 4);
        bad.u32(16);
        bad.key("muse-glimmer.block_count", 4);
        bad.u32(0);
        bad.pad(32);
        TempFile fb(bad.b);
        const gg::ModelIndex gb = gg::load_gguf_index(fb.path());
        CHECK_THROW_MSG(gg::describe_shape(gb), "shape");
    }

} // namespace

int main()
{
    try
    {
        test_valid_file();
        test_all_scalar_and_array_metadata();
        test_rejects_bad_magic_and_version();
        test_rejects_nonexistent_file();
        test_rejects_truncation();
        test_rejects_bad_string_and_counts();
        test_rejects_bad_alignment();
        test_rejects_bad_tensors();
        test_byte_size_and_type_utils();
        test_shape_hints();
    }
    catch (const std::exception &e)
    {
        std::cerr << "UNEXPECTED EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0)
    {
        std::cerr << g_failures << " of " << g_checks << " checks failed\n";
        return 1;
    }
    std::cout << "OK (" << g_checks << " checks)\n";
    return 0;
}
