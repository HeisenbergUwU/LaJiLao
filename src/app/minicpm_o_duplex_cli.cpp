// MiniCPM-o 5.5 duplex session CLI (1s unit slot protocol).
// Input: 1s-unit raw audio embeddings or a 16 kHz mono PCM16 WAV via the
// Whisper AudioEncoder frontend. Optional Talker TTS code generation.
#include "lajilao/app/cli_backends.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_audio.hpp"
#include "lajilao/models/minicpm_o/minicpm_o_duplex.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace lajilao::models::minicpm_o;

    std::string env_path(const char *name)
    {
        if (const char *env = std::getenv(name))
            if (env[0] != '\0')
                return env;
        return {};
    }

    void usage(const char *argv0)
    {
        std::cerr
            << "Usage: " << argv0 << " [options]\n"
            << "  --model PATH           MiniCPM-o 5.5 Q4_K_M GGUF\n"
            << "  --embeddings FILE      raw float32 [units][10][2048] audio embeddings\n"
            << "  --wav-in FILE          16 kHz mono PCM16 WAV (uses --audio-gguf encoder)\n"
            << "  --audio-gguf PATH      MiniCPM-o-5_5-audio-F16.gguf\n"
            << "  --audio-projector PATH optional fallback audio projector GGUF\n"
            << "  --tts PATH             MiniCPM-o-5_5-tts-F16.gguf (enable Talker codes)\n"
            << "  --tts-projector PATH   MiniCPM-o-5_5-projector-F16.gguf\n"
            << "  --token2wav DIR        token2wav-gguf directory (enable 24k WAV output)\n"
            << "  --codes-out FILE       append each unit's audio codes as int16\n"
            << "  --wav-out FILE         24 kHz mono PCM16 output WAV\n"
            << "  --units N              limit number of units\n"
            << "  --gpus 0,1 | --context N | --split N | --quiet\n"
            << "  --speak-threshold F    binary listen/speak threshold (default 0.3)\n"
            << "  --max-speak-tokens N   (default 20)\n";
    }

    // Minimal 16-bit PCM WAV reader (mono or stereo downmixed to mono).
    bool read_wav_pcm16(const std::string &path, std::vector<int16_t> &pcm, int &sample_rate)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return false;
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
            std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
            return false;
        uint16_t channels = 0, bits = 0;
        size_t pos = 12;
        bool fmt_ok = false;
        pcm.clear();
        while (pos + 8 <= bytes.size())
        {
            const uint32_t chunk_size =
                bytes[pos + 4] | (bytes[pos + 5] << 8) | (bytes[pos + 6] << 16) |
                (bytes[pos + 7] << 24);
            const uint8_t *data = bytes.data() + pos + 8;
            if (std::memcmp(bytes.data() + pos, "fmt ", 4) == 0 && chunk_size >= 16)
            {
                const uint16_t format = data[0] | (data[1] << 8);
                channels = data[2] | (data[3] << 8);
                sample_rate = data[4] | (data[5] << 8) | (data[6] << 16) | (data[7] << 24);
                bits = data[14] | (data[15] << 8);
                fmt_ok = (format == 1 && bits == 16 && channels >= 1);
            }
            else if (std::memcmp(bytes.data() + pos, "data", 4) == 0 && fmt_ok)
            {
                const size_t samples = std::min<size_t>(chunk_size, bytes.size() - pos - 8) / 2;
                pcm.resize(samples / channels);
                for (size_t i = 0; i < pcm.size(); ++i)
                    pcm[i] = static_cast<int16_t>(
                        data[i * channels * 2] | (data[i * channels * 2 + 1] << 8));
                return true;
            }
            pos += 8 + chunk_size + (chunk_size & 1u);
        }
        return false;
    }

    class AudioEncoderFrontend : public DuplexSession::AudioFrontend
    {
    public:
        AudioEncoderFrontend(const std::string &audio_gguf, const std::string &projector,
                             int device)
            : encoder_(audio_gguf, projector, device)
        {
        }
        bool encode_unit(const int16_t *pcm16, int samples, std::vector<float> &out) override
        {
            return encoder_.encode_unit(pcm16, samples, out);
        }
        void reset() override { encoder_.reset(); }

    private:
        AudioEncoder encoder_;
    };
} // namespace

int run_minicpm_o_duplex_cli(int argc, char **argv)
{
    try
    {
        Options opt;
        opt.model_path = env_path("LAJILAO_MINICPM_O_MODEL");
        std::string emb_path, wav_path, audio_gguf, audio_projector, codes_out, wav_out;
        int units_limit = 0;
        float speak_threshold = 0.3f;
        int max_speak_tokens = 20;
        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            auto next = [&]() -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--model")
                opt.model_path = next();
            else if (a == "--embeddings")
                emb_path = next();
            else if (a == "--wav-in")
                wav_path = next();
            else if (a == "--audio-gguf")
                audio_gguf = next();
            else if (a == "--audio-projector")
                audio_projector = next();
            else if (a == "--tts")
                opt.tts_path = next();
            else if (a == "--tts-projector")
                opt.tts_projector_path = next();
            else if (a == "--token2wav")
                opt.token2wav_dir = next();
            else if (a == "--codes-out")
                codes_out = next();
            else if (a == "--wav-out")
                wav_out = next();
            else if (a == "--units")
                units_limit = std::stoi(next());
            else if (a == "--gpus")
            {
                const std::string g = next();
                const auto comma = g.find(',');
                opt.device0 = std::stoi(g.substr(0, comma));
                if (comma != std::string::npos)
                {
                    opt.device1 = std::stoi(g.substr(comma + 1));
                    opt.num_gpus = 2;
                }
                else
                    opt.num_gpus = 1;
            }
            else if (a == "--context")
                opt.context = std::stoi(next());
            else if (a == "--split")
                opt.split_layer = std::stoi(next());
            else if (a == "--speak-threshold")
                speak_threshold = std::stof(next());
            else if (a == "--max-speak-tokens")
                max_speak_tokens = std::stoi(next());
            else if (a == "--quiet")
                opt.verbose = false;
            else if (a == "--help" || a == "-h")
            {
                usage(argv[0]);
                return 0;
            }
            else
                throw std::runtime_error("unknown option: " + a);
        }
        if (opt.model_path.empty())
            throw std::runtime_error("no model: pass --model or set LAJILAO_MINICPM_O_MODEL");
        if (emb_path.empty() && wav_path.empty())
            throw std::runtime_error("pass --embeddings or --wav-in");

        std::vector<float> emb_units;
        std::vector<int16_t> wav;
        int sample_rate = 0;
        if (!wav_path.empty())
        {
            if (audio_gguf.empty())
                throw std::runtime_error("--wav-in requires --audio-gguf");
            if (!read_wav_pcm16(wav_path, wav, sample_rate) || sample_rate != 16000)
                throw std::runtime_error("unsupported WAV: need 16 kHz mono PCM16");
        }
        else
        {
            std::ifstream in(emb_path, std::ios::binary);
            if (!in)
                throw std::runtime_error("cannot open embeddings file: " + emb_path);
            in.seekg(0, std::ios::end);
            const std::streamoff bytes = in.tellg();
            in.seekg(0);
            const size_t per_unit = static_cast<size_t>(10) * kHidden;
            emb_units.resize(static_cast<size_t>(bytes) / sizeof(float));
            in.read(reinterpret_cast<char *>(emb_units.data()),
                    static_cast<std::streamsize>(emb_units.size() * sizeof(float)));
            if (!in)
                throw std::runtime_error("failed to read embeddings file");
            emb_units.resize(emb_units.size() / per_unit * per_unit);
            if (emb_units.empty())
                throw std::runtime_error("embeddings file has no complete 1s unit");
        }

        DuplexSession session(opt);
        if (!wav_path.empty())
            session.set_audio_frontend(std::make_unique<AudioEncoderFrontend>(
                audio_gguf, audio_projector, opt.device0));
        session.reset();

        std::ofstream codes_file;
        if (!codes_out.empty())
        {
            codes_file.open(codes_out, std::ios::binary | std::ios::trunc);
            if (!codes_file)
                throw std::runtime_error("cannot open --codes-out: " + codes_out);
        }

        std::vector<int16_t> out_pcm;
        int units = 0;
        if (!wav_path.empty())
            units = static_cast<int>((wav.size() + 15999) / 16000);
        else
            units = static_cast<int>(emb_units.size() / (static_cast<size_t>(10) * kHidden));
        if (units_limit > 0)
            units = std::min(units, units_limit);

        for (int u = 0; u < units; ++u)
        {
            DuplexUnitOutput out;
            if (!wav_path.empty())
            {
                const size_t start = static_cast<size_t>(u) * 16000;
                const int n = static_cast<int>(std::min<size_t>(16000, wav.size() - start));
                out = session.process_pcm16(wav.data() + start, n, speak_threshold,
                                            max_speak_tokens);
            }
            else
            {
                const size_t per_unit = static_cast<size_t>(10) * kHidden;
                out = session.process_audio_embeddings(
                    emb_units.data() + static_cast<size_t>(u) * per_unit, 10, speak_threshold,
                    max_speak_tokens);
            }
            std::printf(
                "unit=%d %s p_speak=%.4f end_of_turn=%d tokens=%zu codes=%zu pcm=%zu "
                "text=\"%s\"\n",
                out.unit_index, out.is_listen ? "LISTEN" : "SPEAK", out.p_speak,
                out.end_of_turn ? 1 : 0, out.tokens.size(), out.audio_codes.size(),
                out.pcm24k.size(), out.text.c_str());
            std::fflush(stdout);
            if (!out.pcm24k.empty())
                out_pcm.insert(out_pcm.end(), out.pcm24k.begin(), out.pcm24k.end());
            if (codes_file)
            {
                for (int32_t c : out.audio_codes)
                {
                    const int16_t v = static_cast<int16_t>(c);
                    codes_file.write(reinterpret_cast<const char *>(&v), sizeof(v));
                }
            }
        }
        if (!wav_out.empty())
        {
            std::ofstream wf(wav_out, std::ios::binary);
            if (!wf)
                throw std::runtime_error("cannot open --wav-out: " + wav_out);
            const uint32_t data_bytes = static_cast<uint32_t>(out_pcm.size() * 2);
            const uint32_t riff_size = 36 + data_bytes;
            auto w16 = [&](uint16_t v) { wf.write(reinterpret_cast<const char *>(&v), 2); };
            auto w32 = [&](uint32_t v) { wf.write(reinterpret_cast<const char *>(&v), 4); };
            wf.write("RIFF", 4);
            w32(riff_size);
            wf.write("WAVEfmt ", 8);
            w32(16);
            w16(1);
            w16(1);
            w32(24000);
            w32(24000 * 2);
            w16(2);
            w16(16);
            wf.write("data", 4);
            w32(data_bytes);
            wf.write(reinterpret_cast<const char *>(out_pcm.data()), data_bytes);
        }
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
