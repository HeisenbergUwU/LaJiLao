#include "lajilao/core/gguf.hpp"

#include <cstring>
#include <iostream>
#include <string>

namespace gg = lajilao::gguf;

namespace
{

    void print_value(const gg::Value &v)
    {
        switch (v.kind)
        {
        case gg::Kind::Text:
            std::cout << '"' << v.text << '"';
            break;
        case gg::Kind::Bool:
            std::cout << (v.as_bool() ? "true" : "false");
            break;
        case gg::Kind::F32:
        case gg::Kind::F64:
            std::cout << v.as_f64();
            break;
        case gg::Kind::List:
            std::cout << '[' << v.items.size() << " x " << gg::kind_name(v.item_kind) << ']';
            break;
        case gg::Kind::I8:
        case gg::Kind::I16:
        case gg::Kind::I32:
        case gg::Kind::I64:
            std::cout << v.as_i64();
            break;
        default:
            std::cout << v.as_u64();
            break;
        }
    }

    void usage(const char *argv0)
    {
        std::cerr << "Usage: " << argv0
                  << " <model.gguf> [--metadata] [--tensors] [--all]\n";
    }

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        usage(argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    bool show_metadata = false, show_tensors = false;
    for (int i = 2; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--metadata") == 0)
            show_metadata = true;
        else if (std::strcmp(argv[i], "--tensors") == 0)
            show_tensors = true;
        else if (std::strcmp(argv[i], "--all") == 0)
            show_metadata = show_tensors = true;
        else
        {
            usage(argv[0]);
            return 2;
        }
    }
    try
    {
        const gg::ModelIndex m = gg::load_gguf_index(path);
        std::cout << "file: " << path << '\n'
                  << "version: " << m.format_version << '\n'
                  << "alignment: " << m.alignment << '\n'
                  << "file_size: " << m.file_size << '\n'
                  << "payload_offset: " << m.payload_offset << '\n'
                  << "attribute_count: " << m.attributes.size() << '\n'
                  << "tensor_count: " << m.tensors.size() << '\n'
                  << "dense_tensors: " << m.dense_tensors << '\n'
                  << "quantized_tensors: " << m.quantized_tensors << '\n'
                  << "parameter_count: " << m.parameter_count << '\n'
                  << "tensor_bytes: " << m.tensor_bytes << '\n';
        if (auto arch = m.text("general.architecture"))
            std::cout << "architecture: " << *arch << '\n';
        if (auto name = m.text("general.name"))
            std::cout << "name: " << *name << '\n';
        const gg::ShapeHints sh = gg::describe_shape(m);
        if (sh.has_any)
        {
            std::cout << "shape: layers=" << sh.block_count
                      << " embedding=" << sh.embedding_length
                      << " ffn=" << sh.feed_forward_length
                      << " heads=" << sh.attention_heads
                      << " kv_heads=" << sh.kv_heads
                      << " context=" << sh.context_length << '\n';
        }
        if (show_metadata)
        {
            std::cout << "\nmetadata:\n";
            for (const auto &a : m.attributes)
            {
                std::cout << "  " << a.key << " (" << gg::kind_name(a.value.kind) << ") = ";
                print_value(a.value);
                std::cout << '\n';
            }
        }
        if (show_tensors)
        {
            std::cout << "\ntensors:\n";
            for (const auto &t : m.tensors)
            {
                std::cout << "  " << t.name << " type=" << gg::quant_name(t.type)
                          << "(" << t.type << ") shape=[";
                for (size_t i = 0; i < t.dims.size(); ++i)
                {
                    if (i)
                        std::cout << ',';
                    std::cout << t.dims[i];
                }
                std::cout << "] elems=" << t.num_elements << " bytes=" << t.num_bytes
                          << " offset=" << t.offset << '\n';
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
