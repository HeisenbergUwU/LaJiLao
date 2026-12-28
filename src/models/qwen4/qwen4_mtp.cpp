// Qwen4 MTP speculative drafter.
// Dependency graph:
//   qwen4_mtp.cpp -> qwen4_mtp.hpp (public MtpRuntime)
//                 -> qwen4_mtp_kernels.hpp + qwen4_*.hpp (kernel launches)
//                 -> qwen4_mtp.cu (kernel implementations)
// Used by qwen4_model.cpp only on the TP path when Options::mtp_path is set.
#include "lajilao/models/qwen4/qwen4_mtp.hpp"
#include "lajilao/models/qwen4/qwen4_internal.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"

namespace lajilao::models::qwen4
{
    namespace
    {
        [[noreturn]] void mtp_fail(const std::string &msg)
        {
            throw std::runtime_error("Qwen4 MTP: " + msg);
        }

        void cuda_ok(cudaError_t err, const char *op, int dev)
        {
            if (err != cudaSuccess)
                mtp_fail(std::string(op) + " failed on device " + std::to_string(dev) + ": " +
                         cudaGetErrorString(err));
        }

        struct DenseEntry
        {
            std::string kind;
            int rows = 0;
            int cols = 0;
            size_t offset = 0;
            size_t bytes = 0;
        };

        std::map<std::string, DenseEntry> parse_dense_txt(const std::string &path)
        {
            std::ifstream f(path);
            if (!f)
                mtp_fail("cannot open " + path);
            std::map<std::string, DenseEntry> out;
            std::string line;
            while (std::getline(f, line))
            {
                if (line.empty())
                    continue;
                std::istringstream ss(line);
                std::string name, kind;
                DenseEntry e;
                if (!(ss >> name >> kind >> e.rows >> e.cols >> e.offset >> e.bytes))
                    mtp_fail("bad dense.txt line: " + line);
                e.kind = kind;
                out[name] = e;
            }
            return out;
        }

        void pack_q8_raw(const uint8_t *raw, int K, int N, int8_t *out_q, uint16_t *out_d)
        {
            const int blocks = K / 32;
            const size_t nblocks = static_cast<size_t>(N) * static_cast<size_t>(blocks);
            for (size_t idx = 0; idx < nblocks; ++idx)
            {
                const uint8_t *blk = raw + idx * 34u;
                uint16_t d;
                std::memcpy(&d, blk, sizeof(d));
                out_d[idx] = d;
                std::memcpy(out_q + idx * 32u, blk + 2, 32u);
            }
        }

        float bf16_bits_to_f32(uint16_t b)
        {
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        }

        struct Q8Owned
        {
            Q8Packed p;
            std::unique_ptr<DeviceBuffer> buf;
        };
    } // namespace

    struct MtpRuntime::Impl
    {
        int device = 0;
        int context = 4096;
        float eps = 1e-6f;
        size_t embed_row_bytes = 1152;
        const uint8_t *embed_host_ptr = nullptr;
        size_t embed_host_bytes = 0;

        std::vector<std::unique_ptr<DeviceBuffer>> owned;
        std::vector<Q8Owned> q8_owned;

        Q8Packed fc_embedding, fc_hidden;
        Q8Packed q_proj, k_proj, v_proj, o_proj;
        Q8Packed shared_gu, shared_down;
        Q8Packed ahc_down_ni, ahc_up, mhc_down_ni, mhc_up, fhc_down, fhc_up;

        const float *pre_norm_emb = nullptr;
        const float *pre_norm_hid = nullptr;
        const float *ahc_norm = nullptr;
        const float *mhc_norm = nullptr;
        const float *fhc_norm = nullptr;
        const float *q_norm = nullptr;
        const float *k_norm = nullptr;
        const float *router_f32 = nullptr;

        const uint8_t *embed_dev = nullptr;
        const uint8_t *head_weight = nullptr;
        uint8_t *head_weight_q4 = nullptr;
        const uint8_t *experts = nullptr;

        // Scratch arena pointers.
        float *E = nullptr, *Ex = nullptr, *en = nullptr;
        int8_t *en_q = nullptr;
        uint16_t *en_d = nullptr;
        float *HN = nullptr;
        int8_t *hn_q = nullptr;
        uint16_t *hn_d = nullptr;
        float *h2 = nullptr, *e2 = nullptr, *Rm = nullptr;
        float *xn = nullptr;
        int8_t *xq_xn_q = nullptr;
        uint16_t *xq_xn_d = nullptr;
        float *lo_raw = nullptr;
        float *x = nullptr;
        int8_t *xq_x_q = nullptr;
        uint16_t *xq_x_d = nullptr;
        float *raw = nullptr;
        float *qfull = nullptr, *q_out = nullptr, *gate_sig = nullptr;
        float *kfull = nullptr, *vfull = nullptr;
        uint16_t *qsa_k = nullptr, *qsa_v = nullptr;
        int8_t *qsa_act_q = nullptr;
        uint16_t *qsa_act_d = nullptr;
        float *y = nullptr;
        float *shared_gu_buf = nullptr, *shared_out = nullptr;
        float *router_logits = nullptr;
        int32_t *ids = nullptr;
        float *wts = nullptr, *sg = nullptr;
        int32_t *router_counter = nullptr;
        float *xr = nullptr;
        int8_t *xr_q = nullptr;
        uint16_t *xr_d = nullptr;
        float *gu = nullptr;
        int8_t *act_q = nullptr;
        uint16_t *act_d = nullptr;
        Q81Block *q81_head = nullptr;
        float *head_logits = nullptr;
        int32_t *tok_buf = nullptr;
        int32_t *draft_buf = nullptr;
        std::unique_ptr<DeviceBuffer> scratch;

        Q8Packed make_q8_owned(int K, int N)
        {
            Q8Owned o;
            const size_t qbytes = static_cast<size_t>(N) * static_cast<size_t>(K);
            const size_t dbytes = static_cast<size_t>(N) * static_cast<size_t>(K / 32) * 2u;
            const size_t total = (qbytes + dbytes + 255u) & ~static_cast<size_t>(255u);
            o.buf = std::make_unique<DeviceBuffer>(device, total);
            uint8_t *base = static_cast<uint8_t *>(o.buf->data());
            o.p.q = reinterpret_cast<int8_t *>(base);
            o.p.d = reinterpret_cast<uint16_t *>(base + qbytes);
            o.p.K = K;
            o.p.N = N;
            o.p.tc = nullptr;
            Q8Packed ret = o.p;
            q8_owned.push_back(std::move(o));
            return ret;
        }

        void load_q8_from_dense(const uint8_t *dense, const std::map<std::string, DenseEntry> &idx,
                                const std::string &name, int K, int N, Q8Packed &dst)
        {
            auto it = idx.find(name);
            if (it == idx.end())
                mtp_fail("dense.txt missing " + name);
            const DenseEntry &e = it->second;
            if (e.kind != "q8_0" || e.rows != N || e.cols != K)
                mtp_fail("unexpected tensor metadata for " + name + " (kind=" + e.kind +
                         ", rows=" + std::to_string(e.rows) + ", cols=" + std::to_string(e.cols) +
                         ", expected K=" + std::to_string(K) + ", N=" + std::to_string(N) + ")");
            const size_t expect = static_cast<size_t>(N) * static_cast<size_t>(K / 32) * 34u;
            if (e.bytes != expect)
                mtp_fail("unexpected byte size for " + name);
            dst = make_q8_owned(K, N);
            std::vector<int8_t> q(static_cast<size_t>(N) * static_cast<size_t>(K));
            std::vector<uint16_t> d(static_cast<size_t>(N) * static_cast<size_t>(K / 32));
            pack_q8_raw(dense + e.offset, K, N, q.data(), d.data());
            Device(device).set_current();
            cuda_ok(cudaMemcpy(dst.q, q.data(), q.size(), cudaMemcpyHostToDevice),
                    "upload q8 q", device);
            cuda_ok(cudaMemcpy(dst.d, d.data(), d.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    "upload q8 d", device);
        }

        void load_q8_from_raw_ptr(const uint8_t *raw, int K, int N, Q8Packed &dst,
                                  const char *what)
        {
            (void)what;
            dst = make_q8_owned(K, N);
            std::vector<int8_t> q(static_cast<size_t>(N) * static_cast<size_t>(K));
            std::vector<uint16_t> d(static_cast<size_t>(N) * static_cast<size_t>(K / 32));
            pack_q8_raw(raw, K, N, q.data(), d.data());
            Device(device).set_current();
            cuda_ok(cudaMemcpy(dst.q, q.data(), q.size(), cudaMemcpyHostToDevice),
                    "upload q8 q", device);
            cuda_ok(cudaMemcpy(dst.d, d.data(), d.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    "upload q8 d", device);
        }

        const float *load_f32_norm(const uint8_t *dense,
                                   const std::map<std::string, DenseEntry> &idx,
                                   const std::string &name, int n, float add)
        {
            auto it = idx.find(name);
            if (it == idx.end())
                mtp_fail("dense.txt missing " + name);
            const DenseEntry &e = it->second;
            if (e.kind != "f32" || e.rows != 1 || e.cols != n ||
                e.bytes != static_cast<size_t>(n) * 4u)
                mtp_fail("unexpected norm metadata for " + name);
            std::vector<float> v(static_cast<size_t>(n));
            std::memcpy(v.data(), dense + e.offset, v.size() * sizeof(float));
            if (add != 0.0f)
                for (float &x : v)
                    x += add;
            auto buf = std::make_unique<DeviceBuffer>(device, v.size() * sizeof(float));
            Device(device).set_current();
            cuda_ok(cudaMemcpy(buf->data(), v.data(), v.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "upload norm", device);
            const float *ptr = buf->as<float>();
            owned.push_back(std::move(buf));
            return ptr;
        }

        void load_bf16_matrix_f32(const uint8_t *dense,
                                  const std::map<std::string, DenseEntry> &idx,
                                  const std::string &name, int N, int K,
                                  std::vector<float> &out)
        {
            auto it = idx.find(name);
            if (it == idx.end())
                mtp_fail("dense.txt missing " + name);
            const DenseEntry &e = it->second;
            if (e.kind != "bf16" || e.rows != N || e.cols != K ||
                e.bytes != static_cast<size_t>(N) * static_cast<size_t>(K) * 2u)
                mtp_fail("unexpected bf16 metadata for " + name);
            out.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
            const uint16_t *src = reinterpret_cast<const uint16_t *>(dense + e.offset);
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = bf16_bits_to_f32(src[i]);
        }

        void upload_f32_and_quantize(const std::vector<float> &w, Q8Packed &dst,
                                     int8_t *dst_q, uint16_t *dst_d, int K, int N,
                                     DeviceBuffer &scratch_buf)
        {
            Device(device).set_current();
            cuda_ok(cudaMemcpy(scratch_buf.data(), w.data(), w.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "upload bf16->f32", device);
            kernels::quantize_f32_q8_0_packed(scratch_buf.as<float>(), dst_q, dst_d, K, N,
                                              device, nullptr);
            (void)dst;
        }

        void load_hc(const uint8_t *dense, const std::map<std::string, DenseEntry> &idx,
                     const std::string &prefix, Q8Packed &down_ni, Q8Packed &up,
                     const float *&norm_out, bool with_inject)
        {
            std::vector<float> down, inject, upf;
            load_bf16_matrix_f32(dense, idx, prefix + ".input_mix_weight_down.weight", 256, 8192,
                                 down);
            if (with_inject)
                load_bf16_matrix_f32(dense, idx, prefix + ".block_inject_weight.weight", 4, 8192,
                                     inject);
            load_bf16_matrix_f32(dense, idx, prefix + ".input_mix_weight_up.weight", 8192, 256,
                                 upf);
            const int N = with_inject ? 260 : 256;
            const int K = 8192;
            const int blocks = K / 32;
            const size_t total =
                (static_cast<size_t>(N) * K + static_cast<size_t>(N) * blocks * 2u + 255u) &
                ~static_cast<size_t>(255u);
            auto buf = std::make_unique<DeviceBuffer>(device, total);
            Q8Packed p;
            uint8_t *base = static_cast<uint8_t *>(buf->data());
            p.q = reinterpret_cast<int8_t *>(base);
            p.d = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(N) * K);
            p.K = K;
            p.N = N;
            p.tc = nullptr;
            {
                DeviceBuffer tmp(device, down.size() * sizeof(float));
                Device(device).set_current();
                cuda_ok(cudaMemcpy(tmp.data(), down.data(), down.size() * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "upload hc down", device);
                kernels::quantize_f32_q8_0_packed(tmp.as<float>(), p.q, p.d, K, 256, device,
                                                  nullptr);
                if (with_inject)
                {
                    const size_t off_q = static_cast<size_t>(256) * K;
                    const size_t off_d = static_cast<size_t>(256) * blocks;
                    cuda_ok(cudaMemcpy(tmp.data(), inject.data(), inject.size() * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "upload hc inject", device);
                    kernels::quantize_f32_q8_0_packed(tmp.as<float>(), p.q + off_q,
                                                      p.d + off_d, K, 4, device, nullptr);
                }
            }
            down_ni = p;
            owned.push_back(std::move(buf));

            up = make_q8_owned(256, 8192);
            {
                DeviceBuffer tmp(device, upf.size() * sizeof(float));
                Device(device).set_current();
                cuda_ok(cudaMemcpy(tmp.data(), upf.data(), upf.size() * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "upload hc up", device);
                kernels::quantize_f32_q8_0_packed(tmp.as<float>(), up.q, up.d, 256, 8192,
                                                  device, nullptr);
            }
            norm_out = load_f32_norm(dense, idx, prefix + ".hc_norm.weight", 8192, 0.0f);
        }

        void load(const std::string &model_path, const std::string &mtp_dir,
                  const uint8_t *embed_host, size_t embed_bytes, size_t embed_row_bytes_in,
                  int dev, int ctx, float eps_in)
        {
            device = dev;
            context = ctx;
            eps = eps_in;
            embed_host_ptr = embed_host;
            embed_host_bytes = embed_bytes;
            embed_row_bytes = embed_row_bytes_in;
            Device(device).set_current();
            cuda_ok(cudaSetDevice(device), "cudaSetDevice", device);

            const std::string dense_path = mtp_dir + "/dense.bin";
            const std::string dense_txt = mtp_dir + "/dense.txt";
            const std::string experts_path = mtp_dir + "/experts.bin";
            const std::string experts_txt = mtp_dir + "/experts.txt";

            // Verify experts.txt geometry.
            {
                std::ifstream f(experts_txt);
                if (!f)
                    mtp_fail("cannot open " + experts_txt);
                std::map<std::string, std::string> kv;
                std::string line;
                while (std::getline(f, line))
                {
                    std::istringstream ss(line);
                    std::string k, v;
                    if (ss >> k >> v)
                        kv[k] = v;
                }
                if (kv["format"] != "native" || kv["gu_type"] != "8" || kv["d_type"] != "8" ||
                    std::stoi(kv["n_expert"]) != 256 || std::stoi(kv["n_embd"]) != 2048 ||
                    std::stoi(kv["n_ff"]) != 512 ||
                    std::stoull(kv["blob_bytes"]) != 3342336ull)
                    mtp_fail("unexpected experts.txt geometry");
            }

            MappedFile dense_file(dense_path);
            MappedFile experts_file(experts_path);
            const auto idx = parse_dense_txt(dense_txt);
            const uint8_t *dense = dense_file.data();
            if (dense_file.size() < 1024u)
                mtp_fail("dense.bin too small");

            // Dense Q8_0 matrices.
            load_q8_from_dense(dense, idx, "fc_embedding.weight", 2048, 2048, fc_embedding);
            load_q8_from_dense(dense, idx, "fc_hidden.weight", 2048, 2048, fc_hidden);
            load_q8_from_dense(dense, idx, "self_attn.q_proj.weight", 2048, 8192, q_proj);
            load_q8_from_dense(dense, idx, "self_attn.k_proj.weight", 2048, 512, k_proj);
            load_q8_from_dense(dense, idx, "self_attn.v_proj.weight", 2048, 512, v_proj);
            load_q8_from_dense(dense, idx, "self_attn.o_proj.weight", 4096, 2048, o_proj);
            load_q8_from_dense(dense, idx, "mlp.shared_expert.down_proj.weight", 512, 2048,
                               shared_down);
            {
                auto itg = idx.find("mlp.shared_expert.gate_proj.weight");
                auto itu = idx.find("mlp.shared_expert.up_proj.weight");
                if (itg == idx.end() || itu == idx.end())
                    mtp_fail("dense.txt missing shared gate/up");
                if (itg->second.rows != 512 || itg->second.cols != 2048 ||
                    itu->second.rows != 512 || itu->second.cols != 2048)
                    mtp_fail("unexpected shared gate/up shape");
                shared_gu = make_q8_owned(2048, 1024);
                std::vector<int8_t> q(static_cast<size_t>(1024) * 2048u);
                std::vector<uint16_t> d(static_cast<size_t>(1024) * 64u);
                pack_q8_raw(dense + itg->second.offset, 2048, 512, q.data(), d.data());
                pack_q8_raw(dense + itu->second.offset, 2048, 512, q.data() + 512 * 2048,
                            d.data() + 512 * 64);
                Device(device).set_current();
                cuda_ok(cudaMemcpy(shared_gu.q, q.data(), q.size(), cudaMemcpyHostToDevice),
                        "upload shared gu q", device);
                cuda_ok(cudaMemcpy(shared_gu.d, d.data(), d.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice),
                        "upload shared gu d", device);
            }

            pre_norm_emb =
                load_f32_norm(dense, idx, "pre_fc_norm_embedding.weight", 2048, 0.0f);
            pre_norm_hid =
                load_f32_norm(dense, idx, "pre_fc_norm_hidden.weight", 8192, 0.0f);
            q_norm = load_f32_norm(dense, idx, "self_attn.q_norm.weight", 256, 0.0f);
            k_norm = load_f32_norm(dense, idx, "self_attn.k_norm.weight", 256, 0.0f);

            load_hc(dense, idx, "attn_hyper_connection", ahc_down_ni, ahc_up, ahc_norm, true);
            load_hc(dense, idx, "mlp_hyper_connection", mhc_down_ni, mhc_up, mhc_norm, true);
            load_hc(dense, idx, "hyper_connection_mixer", fhc_down, fhc_up, fhc_norm, false);

            // Router: 256 BF16 rows + shared expert gate BF16 row, widened to F32.
            {
                std::vector<float> rg, sgv;
                load_bf16_matrix_f32(dense, idx, "mlp.gate.weight", 256, 2048, rg);
                auto its = idx.find("mlp.shared_expert_gate.weight");
                if (its == idx.end() || its->second.rows != 1 || its->second.cols != 2048 ||
                    its->second.kind != "bf16")
                    mtp_fail("unexpected shared_expert_gate metadata");
                const uint16_t *ssrc =
                    reinterpret_cast<const uint16_t *>(dense + its->second.offset);
                sgv.resize(2048);
                for (int i = 0; i < 2048; ++i)
                    sgv[i] = bf16_bits_to_f32(ssrc[i]);
                std::vector<float> all(static_cast<size_t>(257) * 2048u);
                std::memcpy(all.data(), rg.data(), rg.size() * sizeof(float));
                std::memcpy(all.data() + static_cast<size_t>(256) * 2048u, sgv.data(),
                            sgv.size() * sizeof(float));
                auto buf = std::make_unique<DeviceBuffer>(device, all.size() * sizeof(float));
                Device(device).set_current();
                cuda_ok(cudaMemcpy(buf->data(), all.data(), all.size() * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "upload router f32", device);
                router_f32 = buf->as<float>();
                owned.push_back(std::move(buf));
            }

            // Routed experts packed per expert into one buffer.
            {
                auto exp = std::make_unique<DeviceBuffer>(
                    device, static_cast<size_t>(256) * 3342336ull);
                const int8_t *base = reinterpret_cast<const int8_t *>(exp->data());
                uint8_t *ebase = static_cast<uint8_t *>(exp->data());
                std::vector<uint8_t> host_pack(3342336u);
                for (int e = 0; e < 256; ++e)
                {
                    const uint8_t *raw =
                        experts_file.data() + static_cast<size_t>(e) * 3342336u;
                    int8_t *pq = reinterpret_cast<int8_t *>(host_pack.data());
                    // gate: q then d
                    pack_q8_raw(raw, 2048, 512, pq + 0,
                                reinterpret_cast<uint16_t *>(host_pack.data() + 512 * 2048));
                    // up
                    pack_q8_raw(raw + 512 * 64 * 34, 2048, 512, pq + 1114112,
                                reinterpret_cast<uint16_t *>(host_pack.data() + 2162688));
                    // down
                    pack_q8_raw(raw + 2 * 512 * 64 * 34, 512, 2048, pq + 2228224,
                                reinterpret_cast<uint16_t *>(host_pack.data() + 3276800));
                    cuda_ok(cudaMemcpy(ebase + static_cast<size_t>(e) * 3342336u, host_pack.data(),
                                       3342336u, cudaMemcpyHostToDevice),
                            "upload expert", device);
                }
                experts = reinterpret_cast<const uint8_t *>(exp->data());
                (void)base;
                owned.push_back(std::move(exp));
            }

            // Target embedding table on device (for device token lookups).
            {
                auto emb = std::make_unique<DeviceBuffer>(device, embed_host_bytes);
                Device(device).set_current();
                cuda_ok(cudaMemcpy(emb->data(), embed_host, embed_host_bytes,
                                   cudaMemcpyHostToDevice),
                        "upload embedding table", device);
                embed_dev = reinterpret_cast<const uint8_t *>(emb->data());
                owned.push_back(std::move(emb));
            }

            // Target LM head: Q6_K file weights converted chunk-wise into a Q4_K
            // decode copy (the drafter's head is the hot path of every draft step).
            {
                MappedFile model_file(model_path);
                const gguf::ModelIndex midx =
                    gguf::load_gguf_index(model_file.data(), model_file.size(), model_path);
                const gguf::Tensor *tw = midx.tensor("output.weight");
                if (!tw)
                    mtp_fail("target model has no output.weight");
                if (tw->type != 14 || static_cast<int>(tw->dims.size()) != 2 ||
                    tw->dims[0] != kHidden || tw->dims[1] != kVocab)
                    mtp_fail("target output.weight is not Q6_K [2048, 248320]");
                const size_t q4bytes = static_cast<size_t>(kVocab) *
                                       static_cast<size_t>(kHidden / 256) * 144u;
                auto hq4 = std::make_unique<DeviceBuffer>(device, q4bytes + 256u);
                const int row_nb = kHidden / 256;
                constexpr int kRows = 8192;
                auto q6tmp = std::make_unique<DeviceBuffer>(
                    device, static_cast<size_t>(kRows) * row_nb * 210u);
                const uint8_t *src = model_file.data() + midx.payload_offset + tw->offset;
                Device(device).set_current();
                for (int r = 0; r < kVocab; r += kRows)
                {
                    const int nr = std::min(kRows, kVocab - r);
                    const size_t bytes = static_cast<size_t>(nr) * row_nb * 210u;
                    cuda_ok(cudaMemcpy(q6tmp->data(),
                                       src + static_cast<size_t>(r) * row_nb * 210u, bytes,
                                       cudaMemcpyHostToDevice),
                            "upload head q6 chunk", device);
                    kernels::convert_q6k_to_q4k(
                        q6tmp->data(),
                        static_cast<uint8_t *>(hq4->data()) +
                            static_cast<size_t>(r) * row_nb * 144u,
                        kHidden, nr, device, nullptr);
                }
                cuda_ok(cudaDeviceSynchronize(), "MTP head q4 convert sync", device);
                head_weight_q4 = static_cast<uint8_t *>(hq4->data());
                head_weight = nullptr;
                owned.push_back(std::move(hq4));
            }

            // Scratch arena.
            size_t total = 0;
            auto al = [](size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); };
            const size_t qsa_cache = static_cast<size_t>(2) * static_cast<size_t>(context) * 256u *
                                     sizeof(uint16_t);
            const size_t tok_bytes = static_cast<size_t>(context + 2) * sizeof(int32_t);
            total += al(2048 * 4) * 3;                       // E Ex en
            total += al(2048) + al(64 * 2);                  // en_q en_d
            total += al(8192 * 4);                           // HN
            total += al(8192) + al(256 * 2);                 // hn_q hn_d
            total += al(8192 * 4) + al(2048 * 4) + al(8192 * 4); // h2 e2 Rm
            total += al(8192 * 4) + al(8192) + al(256 * 2) + al(260 * 4); // xn xq_xn lo_raw
            total += al(2048 * 4) + al(2048) + al(64 * 2);   // x xq_x
            total += al(4 * 4);                              // raw
            total += al(8192 * 4) + al(4096 * 4) * 2 + al(512 * 4) * 2; // qfull q_out gate_sig k v
            total += al(qsa_cache) * 2;                      // qsa_k qsa_v
            total += al(4096) + al(128 * 2);                 // qsa_act
            total += al(2048 * 4);                           // y
            total += al(1024 * 4) + al(2048 * 4);            // shared gu/out
            total += al(257 * 4) + al(8 * 4) + al(8 * 4) + al(4) + al(4); // router
            total += al(2048 * 4) + al(2048) + al(64 * 2);   // xr xr_q xr_d
            total += al(8 * 1024 * 4) + al(8 * 512) + al(8 * 16 * 2); // gu act
            total += al(64 * sizeof(Q81Block));              // q81_head
            total += al(static_cast<size_t>(kVocab) * sizeof(float)); // head logits
            total += al(tok_bytes) + al(16 * sizeof(int32_t)); // token bufs
            scratch = std::make_unique<DeviceBuffer>(device, total);
            uint8_t *p = static_cast<uint8_t *>(scratch->data());
            auto take = [&](size_t bytes) -> void *
            {
                void *r = p;
                p += al(bytes);
                return r;
            };
            E = static_cast<float *>(take(2048 * 4));
            Ex = static_cast<float *>(take(2048 * 4));
            en = static_cast<float *>(take(2048 * 4));
            en_q = static_cast<int8_t *>(take(2048));
            en_d = static_cast<uint16_t *>(take(64 * 2));
            HN = static_cast<float *>(take(8192 * 4));
            hn_q = static_cast<int8_t *>(take(8192));
            hn_d = static_cast<uint16_t *>(take(256 * 2));
            h2 = static_cast<float *>(take(8192 * 4));
            e2 = static_cast<float *>(take(2048 * 4));
            Rm = static_cast<float *>(take(8192 * 4));
            xn = static_cast<float *>(take(8192 * 4));
            xq_xn_q = static_cast<int8_t *>(take(8192));
            xq_xn_d = static_cast<uint16_t *>(take(256 * 2));
            lo_raw = static_cast<float *>(take(260 * 4));
            x = static_cast<float *>(take(2048 * 4));
            xq_x_q = static_cast<int8_t *>(take(2048));
            xq_x_d = static_cast<uint16_t *>(take(64 * 2));
            raw = static_cast<float *>(take(4 * 4));
            qfull = static_cast<float *>(take(8192 * 4));
            q_out = static_cast<float *>(take(4096 * 4));
            gate_sig = static_cast<float *>(take(4096 * 4));
            kfull = static_cast<float *>(take(512 * 4));
            vfull = static_cast<float *>(take(512 * 4));
            qsa_k = static_cast<uint16_t *>(take(qsa_cache));
            qsa_v = static_cast<uint16_t *>(take(qsa_cache));
            qsa_act_q = static_cast<int8_t *>(take(4096));
            qsa_act_d = static_cast<uint16_t *>(take(128 * 2));
            y = static_cast<float *>(take(2048 * 4));
            shared_gu_buf = static_cast<float *>(take(1024 * 4));
            shared_out = static_cast<float *>(take(2048 * 4));
            router_logits = static_cast<float *>(take(257 * 4));
            ids = static_cast<int32_t *>(take(8 * 4));
            wts = static_cast<float *>(take(8 * 4));
            sg = static_cast<float *>(take(4));
            router_counter = static_cast<int32_t *>(take(4));
            xr = static_cast<float *>(take(2048 * 4));
            xr_q = static_cast<int8_t *>(take(2048));
            xr_d = static_cast<uint16_t *>(take(64 * 2));
            gu = static_cast<float *>(take(8 * 1024 * 4));
            act_q = static_cast<int8_t *>(take(8 * 512));
            act_d = static_cast<uint16_t *>(take(8 * 16 * 2));
            q81_head = static_cast<Q81Block *>(take(64 * sizeof(Q81Block)));
            head_logits = static_cast<float *>(take(static_cast<size_t>(kVocab) * sizeof(float)));
            tok_buf = static_cast<int32_t *>(take(tok_bytes));
            draft_buf = static_cast<int32_t *>(take(16 * sizeof(int32_t)));

            cuda_ok(cudaDeviceSynchronize(), "MTP load sync", device);
            reset(nullptr);
        }

        void reset(cudaStream_t stream)
        {
            Device(device).set_current();
            const size_t qsa_cache = static_cast<size_t>(2) * static_cast<size_t>(context) * 256u *
                                     sizeof(uint16_t);
            cuda_ok(cudaMemsetAsync(qsa_k, 0, qsa_cache, stream), "memset qsa_k", device);
            cuda_ok(cudaMemsetAsync(qsa_v, 0, qsa_cache, stream), "memset qsa_v", device);
            cuda_ok(cudaMemsetAsync(router_counter, 0, sizeof(int32_t), stream),
                    "memset router_counter", device);
            if (stream == nullptr)
                cuda_ok(cudaDeviceSynchronize(), "MTP reset sync", device);
        }

        void forward(const float *d_R, const int32_t *d_tok, int pos, int32_t *d_tok_out,
                     cudaStream_t stream)
        {
            if (pos < 0 || pos >= context)
                mtp_fail("position out of MTP dense context");
            using namespace kernels;
            const int dev = device;
            cudaStream_t s = stream;
            const int ctx = context;

            embed_iq4_dequant(embed_dev, embed_row_bytes, d_tok, E, kHidden, dev, s);
            rmsnorm_f32(E, pre_norm_emb, en, kHidden, eps, dev, s);
            quantize_split_from_f32(en, en_q, en_d, kHidden, dev, s);
            gemv_q8_0(fc_embedding, en_q, en_d, e2, dev, s);

            rmsnorm_f32(d_R, pre_norm_hid, HN, kHcDim, eps, dev, s);
            quantize_split_from_f32(HN, hn_q, hn_d, kHcDim, dev, s);
            for (int c = 0; c < kHc; ++c)
                gemv_q8_0(fc_hidden, hn_q + c * kHidden, hn_d + c * (kHidden / 32),
                          h2 + c * kHidden, dev, s);
            mtp_add_bcast4(h2, e2, Rm, kHc, kHidden, dev, s);

            grouped_rmsnorm_split(Rm, ahc_norm, xn, xq_xn_q, xq_xn_d, kHc, kHidden, eps, dev, s);
            gemv_q8_0(ahc_down_ni, xq_xn_q, xq_xn_d, lo_raw, dev, s);
            hc_up_finalize(ahc_up, lo_raw, xn, x, xq_x_q, xq_x_d, nullptr, kHidden, dev, s);

            gemv_q8_0(q_proj, xq_x_q, xq_x_d, qfull, dev, s);
            gemv_q8_0(k_proj, xq_x_q, xq_x_d, kfull, dev, s);
            gemv_q8_0(v_proj, xq_x_q, xq_x_d, vfull, dev, s);
            qsa_q_prep(qfull, q_norm, pos, q_out, gate_sig, dev, s);
            qsa_kv_prep(kfull, vfull, k_norm, qsa_k, qsa_v, pos, ctx, dev, s);
            qsa_attention_short(q_out, gate_sig, qsa_k, qsa_v, pos, ctx, qsa_act_q, qsa_act_d,
                                dev, s);
            gemv_q8_0(o_proj, qsa_act_q, qsa_act_d, y, dev, s);
            hc_write(Rm, y, lo_raw + kHcRank, kHc, kHidden, 0.25f, dev, s);

            grouped_rmsnorm_split(Rm, mhc_norm, xn, xq_xn_q, xq_xn_d, kHc, kHidden, eps, dev, s);
            gemv_q8_0(mhc_down_ni, xq_xn_q, xq_xn_d, lo_raw, dev, s);
            hc_up_finalize(mhc_up, lo_raw, xn, x, xq_x_q, xq_x_d, nullptr, kHidden, dev, s);

            router_gemv_topk(router_f32, x, router_logits, kHidden, kExperts + 1, ids, wts, sg,
                             router_counter, dev, s);
            gemv_q8_0(shared_gu, xq_x_q, xq_x_d, shared_gu_buf, dev, s);
            gemv_q8_0_shared_down(shared_down, shared_gu_buf, shared_out, dev, s);

            quantize_split_from_f32(x, xr_q, xr_d, kHidden, dev, s);
            mtp_moe_gate_up(experts, ids, xr_q, xr_d, gu, dev, s);
            swiglu_quantize_split_batch(gu, act_q, act_d, 8, dev, s);
            mtp_moe_down_combine(experts, ids, wts, act_q, act_d, sg, shared_out, y, dev, s);
            hc_write(Rm, y, lo_raw + kHcRank, kHc, kHidden, 0.25f, dev, s);

            if (d_tok_out != nullptr)
            {
                grouped_rmsnorm_split(Rm, fhc_norm, xn, xq_xn_q, xq_xn_d, kHc, kHidden, eps, dev,
                                      s);
                gemv_q8_0(fhc_down, xq_xn_q, xq_xn_d, lo_raw, dev, s);
                hc_up_finalize(fhc_up, lo_raw, xn, x, xq_x_q, xq_x_d, nullptr, kHidden, dev, s);
                quantize_split_from_f32(x, xr_q, xr_d, kHidden, dev, s);
                Q8Packed hp;
                hp.q4 = head_weight_q4;
                hp.K = kHidden;
                hp.N = kVocab;
                gemv_q8_0(hp, xr_q, xr_d, head_logits, dev, s);
                argmax_f32(head_logits, kVocab, d_tok_out, dev, s);
            }
        }
    };

    MtpRuntime::MtpRuntime() : impl_(std::make_unique<Impl>()) {}
    MtpRuntime::~MtpRuntime() = default;

    void MtpRuntime::load(const std::string &model_path, const std::string &mtp_dir,
                          const uint8_t *embed_host, size_t embed_bytes,
                          size_t embed_row_bytes, int device, int context, float eps)
    {
        impl_->load(model_path, mtp_dir, embed_host, embed_bytes, embed_row_bytes, device,
                    context, eps);
    }

    void MtpRuntime::reset(cudaStream_t stream) { impl_->reset(stream); }

    void MtpRuntime::forward(const float *d_R, const int32_t *d_tok, int pos,
                             int32_t *d_tok_out, cudaStream_t stream)
    {
        impl_->forward(d_R, d_tok, pos, d_tok_out, stream);
    }

    int MtpRuntime::device() const { return impl_->device; }
    int MtpRuntime::context() const { return impl_->context; }
    int32_t *MtpRuntime::tok_dev() { return impl_->tok_buf; }
    int32_t *MtpRuntime::draft_dev() { return impl_->draft_buf; }
    const float *MtpRuntime::Rm_dev() const { return impl_->Rm; }

} // namespace lajilao::models::qwen4
