// Standalone MiniCPM-o 5.5 audio encoder runner / embedding dump.
//
// Usage:
//   minicpm_o_audio_dump <audio.gguf> <projector.gguf> <wav> <out.bin>
//                        [--device N] [--offline]
//
// Reads a 16 kHz mono PCM16 WAV, encodes it with the C++/CUDA AudioEncoder and
// writes float32 embeddings (tokens x 2048, row-major) to <out.bin>.
#include "lajilao/models/minicpm_o/minicpm_o_audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    uint32_t rd_u32(const uint8_t *p) { return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24); }
    uint16_t rd_u16(const uint8_t *p) { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }

    std::vector<int16_t> read_wav_pcm16_mono(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open wav: " + path);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (data.size() < 44 || std::memcmp(data.data(), "RIFF", 4) != 0 ||
            std::memcmp(data.data() + 8, "WAVE", 4) != 0)
            throw std::runtime_error("not a RIFF/WAVE file: " + path);
        int channels = 0;
        int sample_rate = 0;
        int bits = 0;
        const uint8_t *pcm = nullptr;
        size_t pcm_bytes = 0;
        size_t pos = 12;
        while (pos + 8 <= data.size())
        {
            const uint8_t *chunk = data.data() + pos;
            const uint32_t size = rd_u32(chunk + 4);
            const size_t body = pos + 8;
            if (body + size > data.size())
                break;
            if (std::memcmp(chunk, "fmt ", 4) == 0 && size >= 16)
            {
                const uint16_t format = rd_u16(data.data() + body);
                channels = rd_u16(data.data() + body + 2);
                sample_rate = static_cast<int>(rd_u32(data.data() + body + 4));
                bits = rd_u16(data.data() + body + 14);
                if (format != 1)
                    throw std::runtime_error("only PCM WAV is supported");
            }
            else if (std::memcmp(chunk, "data", 4) == 0)
            {
                pcm = data.data() + body;
                pcm_bytes = size;
            }
            pos = body + size + (size & 1u);
        }
        if (!pcm || channels <= 0 || sample_rate != 16000 || bits != 16)
            throw std::runtime_error("expected 16 kHz PCM16 WAV");
        const size_t frames = pcm_bytes / (2u * static_cast<size_t>(channels));
        std::vector<int16_t> mono(frames, 0);
        for (size_t i = 0; i < frames; ++i)
        {
            int acc = 0;
            for (int c = 0; c < channels; ++c)
                acc += static_cast<int16_t>(rd_u16(pcm + (i * channels + c) * 2u));
            mono[i] = static_cast<int16_t>(acc / channels);
        }
        return mono;
    }

    void write_f32_bin(const std::string &path, const std::vector<float> &v)
    {
        std::ofstream out(path, std::ios::binary);
        if (!out)
            throw std::runtime_error("cannot write: " + path);
        if (!v.empty())
            out.write(reinterpret_cast<const char *>(v.data()),
                      static_cast<std::streamsize>(v.size() * sizeof(float)));
        if (!out)
            throw std::runtime_error("failed writing: " + path);
    }
} // namespace

int main(int argc, char **argv)
{
    try
    {
        if (argc < 5)
        {
            std::cerr << "usage: " << argv[0]
                      << " <audio.gguf> <projector.gguf> <wav> <out.bin> "
                         "[--device N] [--offline]\n";
            return 2;
        }
        const std::string audio_path = argv[1];
        const std::string projector_path = argv[2];
        const std::string wav_path = argv[3];
        const std::string out_path = argv[4];
        int device = 0;
        bool offline = false;
        for (int i = 5; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--offline")
                offline = true;
            else if (arg == "--device" && i + 1 < argc)
                device = std::stoi(argv[++i]);
            else
            {
                std::cerr << "unknown argument: " << arg << "\n";
                return 2;
            }
        }

        const std::vector<int16_t> pcm = read_wav_pcm16_mono(wav_path);
        std::cout << "pcm_samples=" << pcm.size() << "\n";

        lajilao::models::minicpm_o::AudioEncoder encoder(audio_path, projector_path, device);
        std::cout << "layers=" << encoder.layers() << " hidden=" << encoder.hidden_dim()
                  << " output=" << encoder.output_dim() << " pool=" << encoder.pool_step()
                  << " max_positions=" << encoder.max_positions() << "\n";

        std::vector<float> emb;
        bool ok = false;
        if (offline)
        {
            ok = encoder.encode_offline(pcm.data(), static_cast<int>(pcm.size()), emb);
        }
        else
        {
            const int n = std::min<int>(static_cast<int>(pcm.size()), 16000);
            ok = encoder.encode_unit(pcm.data(), n, emb);
        }
        if (!ok)
        {
            std::cerr << "encoding failed\n";
            return 1;
        }
        const int tokens = static_cast<int>(emb.size() / 2048);
        double max_abs = 0.0;
        double sum = 0.0;
        double sq = 0.0;
        for (float v : emb)
        {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
            sum += v;
            sq += static_cast<double>(v) * v;
        }
        const double mean = emb.empty() ? 0.0 : sum / static_cast<double>(emb.size());
        const double rms = emb.empty() ? 0.0 : std::sqrt(sq / static_cast<double>(emb.size()));
        std::cout << "tokens=" << tokens << " dim=2048 position=" << encoder.position()
                  << " max_abs=" << max_abs << " mean=" << mean << " rms=" << rms << "\n";
        std::cout << "first_values:";
        for (int i = 0; i < std::min<int>(8, static_cast<int>(emb.size())); ++i)
            std::cout << ' ' << emb[static_cast<size_t>(i)];
        std::cout << "\n";
        write_f32_bin(out_path, emb);
        std::cout << "wrote " << out_path << " (" << emb.size() << " floats)\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
