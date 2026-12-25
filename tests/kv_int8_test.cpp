// INT8 KV cache kernel numerical tests (CUDA, sm_75).
// Covers quantization write, GQA-16 attention + split-KV, legacy/generic/dyn
// paths, and invalid head_dim rejection against independent CPU references.
#include "glimmer_internal.hpp"
#include "lajilao/core/device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace
{
    int g_checks = 0;
    int g_failures = 0;

#define CHECK(cond)                                                                 \
    do                                                                              \
    {                                                                               \
        ++g_checks;                                                                 \
        if (!(cond))                                                                \
        {                                                                           \
            ++g_failures;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                           \
    } while (0)

    void check_cuda(cudaError_t err, const char *what)
    {
        if (err != cudaSuccess)
        {
            std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
            std::exit(2);
        }
    }

    template <typename T>
    struct DevBuf
    {
        T *ptr = nullptr;
        size_t count = 0;
        DevBuf() = default;
        explicit DevBuf(size_t n) : count(n)
        {
            if (n > 0)
                check_cuda(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)),
                           "cudaMalloc");
        }
        ~DevBuf()
        {
            if (ptr)
                (void)cudaFree(ptr);
        }
        DevBuf(const DevBuf &) = delete;
        DevBuf &operator=(const DevBuf &) = delete;
        DevBuf(DevBuf &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        void upload(const std::vector<T> &v)
        {
            if (!v.empty())
                check_cuda(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T),
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy H2D");
        }
        std::vector<T> download() const
        {
            std::vector<T> v(count);
            if (count > 0)
                check_cuda(cudaMemcpy(v.data(), ptr, count * sizeof(T),
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy D2H");
            return v;
        }
    };

    float deterministic_value(int seed, int index, float amp = 2.0f)
    {
        const float x = std::sin(static_cast<float>(seed) * 0.731f +
                                 static_cast<float>(index) * 0.193f);
        return amp * x;
    }

    struct RefQuant
    {
        std::vector<int8_t> q;
        std::vector<float> scale;
    };

    RefQuant cpu_quantize_rows(const std::vector<float> &x, int rows, int head_dim)
    {
        RefQuant out;
        out.q.resize(static_cast<size_t>(rows) * static_cast<size_t>(head_dim));
        out.scale.resize(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r)
        {
            const float *row = x.data() + static_cast<size_t>(r) * static_cast<size_t>(head_dim);
            float amax = 0.0f;
            for (int i = 0; i < head_dim; ++i)
                amax = std::fmax(amax, std::fabs(row[i]));
            const float scale = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out.scale[static_cast<size_t>(r)] = scale;
            for (int i = 0; i < head_dim; ++i)
            {
                long v = std::lrint(static_cast<double>(row[i] * inv));
                if (v < -127)
                    v = -127;
                if (v > 127)
                    v = 127;
                out.q[static_cast<size_t>(r) * static_cast<size_t>(head_dim) +
                      static_cast<size_t>(i)] = static_cast<int8_t>(v);
            }
        }
        return out;
    }

    // CPU reference for Q/K RMSNorm (+ optional RoPE) and V passthrough.
    // q: [T][n_head*D], k/v: [T][n_kv*D]; returns normalized q/k and raw v.
    void cpu_qk_norm_rope(const std::vector<float> &q_in, const std::vector<float> &k_in,
                          const std::vector<float> &v_in, const std::vector<float> &q_norm,
                          const std::vector<float> &k_norm, int pos0, int T, int n_head,
                          int n_kv, int D, float eps, float rope_base, bool use_rope,
                          std::vector<float> &q_out, std::vector<float> &k_out,
                          std::vector<float> &v_out)
    {
        q_out = q_in;
        k_out = k_in;
        v_out = v_in;
        auto process = [&](std::vector<float> &x, const std::vector<float> &w, int head,
                           int hcount, int t)
        {
            float *row = x.data() +
                         (static_cast<size_t>(t) * static_cast<size_t>(hcount) +
                          static_cast<size_t>(head)) *
                             static_cast<size_t>(D);
            float sq = 0.0f;
            for (int d = 0; d < D; ++d)
                sq += row[d] * row[d];
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
            for (int d = 0; d < D; ++d)
                row[d] = row[d] * inv * w[static_cast<size_t>(d)];
            if (use_rope)
            {
                const int pos = pos0 + t;
                for (int i = 0; i < D / 2; ++i)
                {
                    const double freq =
                        1.0 / std::pow(static_cast<double>(rope_base),
                                       (2.0 * static_cast<double>(i)) /
                                           static_cast<double>(D));
                    const double ang = static_cast<double>(pos) * freq;
                    const float cs = static_cast<float>(std::cos(ang));
                    const float sn = static_cast<float>(std::sin(ang));
                    const float x0 = row[2 * i];
                    const float x1 = row[2 * i + 1];
                    row[2 * i] = x0 * cs - x1 * sn;
                    row[2 * i + 1] = x0 * sn + x1 * cs;
                }
            }
        };
        for (int t = 0; t < T; ++t)
        {
            for (int h = 0; h < n_head; ++h)
                process(q_out, q_norm, h, n_head, t);
            for (int h = 0; h < n_kv; ++h)
                process(k_out, k_norm, h, n_kv, t);
        }
    }

    // CPU reference attention on dequantized cache.
    // q: [T][n_head*D]; cache_k/cache_v: [positions][n_kv*D].
    std::vector<float> cpu_attention(const std::vector<float> &q,
                                     const std::vector<float> &cache_k,
                                     const std::vector<float> &cache_v, int pos0, int T,
                                     int n_head, int n_kv, int D, int sw_win, float scale)
    {
        std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(n_head) *
                                   static_cast<size_t>(D),
                               0.0f);
        const int heads_per_kv = n_head / n_kv;
        for (int t = 0; t < T; ++t)
        {
            const int pos = pos0 + t;
            const int end_p = pos + 1;
            const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
            for (int h = 0; h < n_head; ++h)
            {
                const int kv_h = h / heads_per_kv;
                const float *qr = q.data() +
                                  (static_cast<size_t>(t) * static_cast<size_t>(n_head) +
                                   static_cast<size_t>(h)) *
                                      static_cast<size_t>(D);
                std::vector<double> scores;
                scores.reserve(static_cast<size_t>(end_p - p0));
                double mx = -std::numeric_limits<double>::infinity();
                for (int p = p0; p < end_p; ++p)
                {
                    const float *kr = cache_k.data() +
                                      (static_cast<size_t>(p) * static_cast<size_t>(n_kv) +
                                       static_cast<size_t>(kv_h)) *
                                          static_cast<size_t>(D);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                    const double s = dot * static_cast<double>(scale);
                    scores.push_back(s);
                    mx = std::max(mx, s);
                }
                double denom = 0.0;
                std::vector<double> p(scores.size());
                for (size_t i = 0; i < scores.size(); ++i)
                {
                    p[i] = std::exp(scores[i] - mx);
                    denom += p[i];
                }
                float *orow = out.data() +
                              (static_cast<size_t>(t) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h)) *
                                  static_cast<size_t>(D);
                for (size_t i = 0; i < scores.size(); ++i)
                {
                    const int pp = p0 + static_cast<int>(i);
                    const float *vr =
                        cache_v.data() +
                        (static_cast<size_t>(pp) * static_cast<size_t>(n_kv) +
                         static_cast<size_t>(kv_h)) *
                            static_cast<size_t>(D);
                    const double w = p[i] / denom;
                    for (int d = 0; d < D; ++d)
                        orow[d] += static_cast<float>(w * static_cast<double>(vr[d]));
                }
            }
        }
        return out;
    }

    void dequantize_cache(const std::vector<int8_t> &q, const std::vector<float> &scale,
                          int positions, int n_kv, int D, std::vector<float> &out)
    {
        out.resize(static_cast<size_t>(positions) * static_cast<size_t>(n_kv) *
                   static_cast<size_t>(D));
        for (int p = 0; p < positions; ++p)
        {
            for (int h = 0; h < n_kv; ++h)
            {
                const float s = scale[static_cast<size_t>(p) * static_cast<size_t>(n_kv) +
                                      static_cast<size_t>(h)];
                for (int d = 0; d < D; ++d)
                {
                    const size_t idx =
                        (static_cast<size_t>(p) * static_cast<size_t>(n_kv) +
                         static_cast<size_t>(h)) *
                            static_cast<size_t>(D) +
                        static_cast<size_t>(d);
                    out[idx] = static_cast<float>(q[idx]) * s;
                }
            }
        }
    }

    void test_write_quant_matches_fp16()
    {
        const int n_head = 32, n_kv = 2, D = 128, T = 4, pos0 = 10;
        const int max_pos = pos0 + T;
        const float eps = 1e-5f;
        const float rope_base = 500000.0f;
        std::vector<float> q(static_cast<size_t>(T) * n_head * D);
        std::vector<float> k(static_cast<size_t>(T) * n_kv * D);
        std::vector<float> v(static_cast<size_t>(T) * n_kv * D);
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = deterministic_value(11, static_cast<int>(i));
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = deterministic_value(17, static_cast<int>(i));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = deterministic_value(23, static_cast<int>(i));
        // All-zero K/V head at (t=0, kv_head=0) to check scale=0 handling.
        for (int d = 0; d < D; ++d)
        {
            k[d] = 0.0f;
            v[d] = 0.0f;
        }
        std::vector<float> qn(D), kn(D);
        for (int d = 0; d < D; ++d)
        {
            qn[d] = 0.75f + 0.01f * static_cast<float>(d);
            kn[d] = 1.05f - 0.005f * static_cast<float>(d);
        }

        for (int use_rope = 0; use_rope <= 1; ++use_rope)
        {
            std::vector<float> q16 = q, k16 = k, v16 = v;
            std::vector<float> q8 = q, k8 = k, v8 = v;
            std::vector<float> qref, kref, vref;
            cpu_qk_norm_rope(q, k, v, qn, kn, pos0, T, n_head, n_kv, D, eps, rope_base,
                             use_rope != 0, qref, kref, vref);

            DevBuf<float> d_q16(q16.size()), d_k16(k16.size()), d_v16(v16.size());
            DevBuf<float> d_q8(q8.size()), d_k8(k8.size()), d_v8(v8.size());
            DevBuf<float> d_qn(qn.size()), d_kn(kn.size());
            DevBuf<__half> d_ck16(static_cast<size_t>(max_pos) * n_kv * D);
            DevBuf<__half> d_cv16(static_cast<size_t>(max_pos) * n_kv * D);
            DevBuf<int8_t> d_ck8(static_cast<size_t>(max_pos) * n_kv * D);
            DevBuf<int8_t> d_cv8(static_cast<size_t>(max_pos) * n_kv * D);
            DevBuf<float> d_sks(static_cast<size_t>(max_pos) * n_kv);
            DevBuf<float> d_svs(static_cast<size_t>(max_pos) * n_kv);
            d_q16.upload(q16);
            d_k16.upload(k16);
            d_v16.upload(v16);
            d_q8.upload(q8);
            d_k8.upload(k8);
            d_v8.upload(v8);
            d_qn.upload(qn);
            d_kn.upload(kn);

            batch_ops::qk_norm_rope_kv_batch_on_device(
                d_q16.ptr, d_k16.ptr, d_v16.ptr, d_qn.ptr, d_kn.ptr, d_ck16.ptr, d_cv16.ptr,
                pos0, T, n_head, n_kv, D, eps, rope_base, use_rope != 0, 0, nullptr);
            batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                d_q8.ptr, d_k8.ptr, d_v8.ptr, d_qn.ptr, d_kn.ptr, d_ck8.ptr, d_cv8.ptr,
                d_sks.ptr, d_svs.ptr, pos0, T, n_head, n_kv, D, eps, rope_base,
                use_rope != 0, 0, nullptr);
            check_cuda(cudaDeviceSynchronize(), "write kernels sync");

            const auto ck16 = d_ck16.download();
            const auto cv16 = d_cv16.download();
            const auto ck8 = d_ck8.download();
            const auto cv8 = d_cv8.download();
            const auto sks = d_sks.download();
            const auto svs = d_svs.download();
            const auto q_fp16 = d_q16.download();
            const auto q_int8 = d_q8.download();

            // Q path should be unchanged between FP16 and INT8 modes.
            float q_max = 0.0f;
            for (size_t i = 0; i < q_fp16.size(); ++i)
                q_max = std::max(q_max, std::fabs(q_fp16[i] - q_int8[i]));
            CHECK(q_max < 1e-5f);

            // Build CPU reference quantization of normalized K and raw V.
            std::vector<float> k_ref_flat(static_cast<size_t>(max_pos) * n_kv * D, 0.0f);
            std::vector<float> v_ref_flat(static_cast<size_t>(max_pos) * n_kv * D, 0.0f);
            for (int t = 0; t < T; ++t)
            {
                for (int h = 0; h < n_kv; ++h)
                {
                    for (int d = 0; d < D; ++d)
                    {
                        const size_t dst =
                            (static_cast<size_t>(pos0 + t) * n_kv + h) * D + d;
                        const size_t src =
                            (static_cast<size_t>(t) * n_kv + h) * D + d;
                        k_ref_flat[dst] = kref[src];
                        v_ref_flat[dst] = vref[src];
                    }
                }
            }
            const int active_rows = max_pos * n_kv;
            const RefQuant ref_k = cpu_quantize_rows(k_ref_flat, active_rows, D);
            const RefQuant ref_v = cpu_quantize_rows(v_ref_flat, active_rows, D);

            for (int p = pos0; p < max_pos; ++p)
            {
                for (int h = 0; h < n_kv; ++h)
                {
                    const size_t si = static_cast<size_t>(p) * n_kv + h;
                    const float ref_sk = ref_k.scale[si];
                    const float ref_sv = ref_v.scale[si];
                    CHECK(std::fabs(sks[si] - ref_sk) <=
                          1e-5f * std::max(1.0f, std::fabs(ref_sk)));
                    CHECK(std::fabs(svs[si] - ref_sv) <=
                          1e-5f * std::max(1.0f, std::fabs(ref_sv)));
                    for (int d = 0; d < D; ++d)
                    {
                        const size_t ci = si * D + d;
                        const int8_t qk = ck8[ci];
                        const int8_t qv = cv8[ci];
                        CHECK(qk >= -127 && qk <= 127);
                        CHECK(qv >= -127 && qv <= 127);
                        const float deq_k = static_cast<float>(qk) * sks[si];
                        const float deq_v = static_cast<float>(qv) * svs[si];
                        const float fp16_k = __half2float(ck16[ci]);
                        const float fp16_v = __half2float(cv16[ci]);
                        CHECK(std::fabs(deq_k - fp16_k) <=
                              0.5f * std::fabs(sks[si]) + 2e-3f);
                        CHECK(std::fabs(deq_v - fp16_v) <=
                              0.5f * std::fabs(svs[si]) + 2e-3f);
                    }
                }
            }
            // Zero head: scale 0 and all-zero quantized values.
            CHECK(sks[static_cast<size_t>(pos0) * n_kv + 0] == 0.0f);
            CHECK(svs[static_cast<size_t>(pos0) * n_kv + 0] == 0.0f);
            for (int d = 0; d < D; ++d)
            {
                const size_t ci = static_cast<size_t>(pos0) * n_kv * D + d;
                CHECK(ck8[ci] == 0);
                CHECK(cv8[ci] == 0);
            }
        }
    }

    void run_attention_case(int n_head, int n_kv, int D, int pos0, int T, int sw_win)
    {
        const int total_pos = pos0 + T;
        const float eps = 1e-5f;
        const float rope_base = 500000.0f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int q_elems = total_pos * n_head * D;
        std::vector<float> q(q_elems), k(static_cast<size_t>(total_pos) * n_kv * D),
            v(static_cast<size_t>(total_pos) * n_kv * D);
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = deterministic_value(31, static_cast<int>(i));
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = deterministic_value(37, static_cast<int>(i));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = deterministic_value(41, static_cast<int>(i));
        std::vector<float> qn(D), kn(D);
        for (int d = 0; d < D; ++d)
        {
            qn[d] = 0.8f + 0.002f * static_cast<float>(d);
            kn[d] = 1.1f - 0.003f * static_cast<float>(d);
        }

        DevBuf<float> d_q(q.size()), d_k(k.size()), d_v(v.size());
        DevBuf<float> d_qn(qn.size()), d_kn(kn.size());
        DevBuf<int8_t> d_ck(static_cast<size_t>(total_pos) * n_kv * D);
        DevBuf<int8_t> d_cv(static_cast<size_t>(total_pos) * n_kv * D);
        DevBuf<float> d_sks(static_cast<size_t>(total_pos) * n_kv);
        DevBuf<float> d_svs(static_cast<size_t>(total_pos) * n_kv);
        d_q.upload(q);
        d_k.upload(k);
        d_v.upload(v);
        d_qn.upload(qn);
        d_kn.upload(kn);
        batch_ops::qk_norm_rope_kv_batch_int8_on_device(
            d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr, d_ck.ptr, d_cv.ptr, d_sks.ptr,
            d_svs.ptr, 0, total_pos, n_head, n_kv, D, eps, rope_base, true, 0, nullptr);
        check_cuda(cudaDeviceSynchronize(), "attention case write sync");

        const auto q_after = d_q.download();
        const auto ck = d_ck.download();
        const auto cv = d_cv.download();
        const auto sks = d_sks.download();
        const auto svs = d_svs.download();
        std::vector<float> k_deq, v_deq;
        dequantize_cache(ck, sks, total_pos, n_kv, D, k_deq);
        dequantize_cache(cv, svs, total_pos, n_kv, D, v_deq);
        const auto q_ref_out = q_after; // attention consumes already normalized Q rows
        // Extract query rows [pos0 .. pos0+T-1].
        std::vector<float> q_query(static_cast<size_t>(T) * n_head * D);
        for (int t = 0; t < T; ++t)
        {
            const float *src = q_ref_out.data() +
                               (static_cast<size_t>(pos0 + t) * n_head) * D;
            std::copy(src, src + static_cast<size_t>(n_head) * D,
                      q_query.data() + static_cast<size_t>(t) * n_head * D);
        }
        const auto ref = cpu_attention(q_query, k_deq, v_deq, pos0, T, n_head, n_kv, D,
                                       sw_win, attn_scale);

        DevBuf<float> d_q_query(q_query.size());
        d_q_query.upload(q_query);
        DevBuf<float> d_out(static_cast<size_t>(T) * n_head * D);
        DevBuf<float> d_split(1024 * 1024);
        batch_ops::gqa_attention_batch_int8_on_device(
            d_q_query.ptr, d_ck.ptr, d_cv.ptr, d_sks.ptr, d_svs.ptr, d_out.ptr, pos0, T,
            n_head, n_kv, D, sw_win, attn_scale, 0, nullptr, d_split.ptr);
        check_cuda(cudaDeviceSynchronize(), "attention case sync");
        const auto got = d_out.download();
        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        if (max_err >= 5e-4f)
            std::fprintf(stderr, "attention max_err=%g (heads=%d kv=%d D=%d T=%d sw=%d)\n",
                         max_err, n_head, n_kv, D, T, sw_win);
        CHECK(max_err < 5e-4f);

        if (n_head / n_kv == 16 && D == 128 && T <= 16 && pos0 + T >= 256 &&
            sw_win == 0)
        {
            // Compare split-KV path against disabled-split rerun.
            setenv("LAJILAO_DISABLE_SPLIT_KV", "1", 1);
            DevBuf<float> d_out_plain(static_cast<size_t>(T) * n_head * D);
            batch_ops::gqa_attention_batch_int8_on_device(
                d_q_query.ptr, d_ck.ptr, d_cv.ptr, d_sks.ptr, d_svs.ptr, d_out_plain.ptr,
                pos0, T, n_head, n_kv, D, sw_win, attn_scale, 0, nullptr, d_split.ptr);
            check_cuda(cudaDeviceSynchronize(), "attention plain sync");
            unsetenv("LAJILAO_DISABLE_SPLIT_KV");
            const auto plain = d_out_plain.download();
            float diff = 0.0f;
            for (size_t i = 0; i < plain.size(); ++i)
                diff = std::max(diff, std::fabs(plain[i] - got[i]));
            CHECK(diff < 1e-4f);
        }
    }

    void test_attention_paths()
    {
        run_attention_case(32, 2, 128, 300, 4, 0);   // GQA-16 + split-KV
        run_attention_case(32, 2, 128, 300, 1, 0);   // GQA-16 decode T=1 + split-KV
        run_attention_case(16, 1, 128, 300, 1, 0);   // TP local layout + split-KV
        run_attention_case(32, 2, 128, 300, 4, 64);  // sliding window + split-KV
        run_attention_case(8, 1, 128, 5, 3, 0);      // legacy head_dim=128
        run_attention_case(8, 2, 64, 7, 3, 0);       // generic head_dim=64
    }

    void test_dyn_matches_batch_and_invalid_head_dim()
    {
        const int n_head = 32, n_kv = 2, D = 128;
        const int pos = 7;
        const float eps = 1e-5f;
        const float rope_base = 500000.0f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(static_cast<size_t>(n_head) * D),
            k(static_cast<size_t>(n_kv) * D), v(static_cast<size_t>(n_kv) * D);
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = deterministic_value(53, static_cast<int>(i));
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = deterministic_value(59, static_cast<int>(i));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = deterministic_value(61, static_cast<int>(i));
        std::vector<float> qn(D), kn(D);
        for (int d = 0; d < D; ++d)
        {
            qn[d] = 0.9f + 0.001f * static_cast<float>(d);
            kn[d] = 1.2f - 0.002f * static_cast<float>(d);
        }

        const int max_pos = pos + 1;
        DevBuf<float> d_qd(q.size()), d_kd(k.size()), d_vd(v.size());
        d_qd.upload(q);
        d_kd.upload(k);
        d_vd.upload(v);
        DevBuf<float> d_qb(q.size()), d_kb(k.size()), d_vb(v.size());
        d_qb.upload(q);
        d_kb.upload(k);
        d_vb.upload(v);
        DevBuf<float> d_qn2(qn.size()), d_kn(kn.size());
        d_qn2.upload(qn);
        d_kn.upload(kn);
        DevBuf<int8_t> d_ckd(static_cast<size_t>(max_pos) * n_kv * D);
        DevBuf<int8_t> d_cvd(static_cast<size_t>(max_pos) * n_kv * D);
        DevBuf<int8_t> d_ckb(static_cast<size_t>(max_pos) * n_kv * D);
        DevBuf<int8_t> d_cvb(static_cast<size_t>(max_pos) * n_kv * D);
        DevBuf<float> d_skd(static_cast<size_t>(max_pos) * n_kv);
        DevBuf<float> d_svd(static_cast<size_t>(max_pos) * n_kv);
        DevBuf<float> d_skb(static_cast<size_t>(max_pos) * n_kv);
        DevBuf<float> d_svb(static_cast<size_t>(max_pos) * n_kv);
        check_cuda(cudaMemset(d_ckd.ptr, 0, d_ckd.count), "memset ckd");
        check_cuda(cudaMemset(d_cvd.ptr, 0, d_cvd.count), "memset cvd");
        check_cuda(cudaMemset(d_ckb.ptr, 0, d_ckb.count), "memset ckb");
        check_cuda(cudaMemset(d_cvb.ptr, 0, d_cvb.count), "memset cvb");
        check_cuda(cudaMemset(d_skd.ptr, 0, d_skd.count * sizeof(float)), "memset skd");
        check_cuda(cudaMemset(d_svd.ptr, 0, d_svd.count * sizeof(float)), "memset svd");
        check_cuda(cudaMemset(d_skb.ptr, 0, d_skb.count * sizeof(float)), "memset skb");
        check_cuda(cudaMemset(d_svb.ptr, 0, d_svb.count * sizeof(float)), "memset svb");
        DevBuf<int32_t> d_pos(1);
        const int32_t pos_host = pos;
        check_cuda(cudaMemcpy(d_pos.ptr, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice),
                   "pos upload");

        glimmer_kernels::qk_norm_rope_kv_int8_dyn(
            d_qd.ptr, d_kd.ptr, d_vd.ptr, d_qn2.ptr, d_kn.ptr, d_ckd.ptr, d_cvd.ptr, d_skd.ptr,
            d_svd.ptr, d_pos.ptr, n_head, n_kv, D, eps, rope_base, true, nullptr);
        batch_ops::qk_norm_rope_kv_batch_int8_on_device(
            d_qb.ptr, d_kb.ptr, d_vb.ptr, d_qn2.ptr, d_kn.ptr, d_ckb.ptr, d_cvb.ptr,
            d_skb.ptr, d_svb.ptr, pos, 1, n_head, n_kv, D, eps, rope_base, true, 0, nullptr);
        check_cuda(cudaDeviceSynchronize(), "dyn write sync");
        const auto qd = d_qd.download(), qb = d_qb.download();
        const auto ckd = d_ckd.download(), ckb = d_ckb.download();
        const auto skd = d_skd.download(), skb = d_skb.download();
        float qmax = 0.0f;
        for (size_t i = 0; i < qd.size(); ++i)
            qmax = std::max(qmax, std::fabs(qd[i] - qb[i]));
        CHECK(qmax < 1e-5f);
        for (size_t i = 0; i < ckd.size(); ++i)
            CHECK(ckd[i] == ckb[i]);
        for (size_t i = 0; i < skd.size(); ++i)
            CHECK(skd[i] == skb[i]);

        DevBuf<float> d_outd(static_cast<size_t>(n_head) * D);
        glimmer_kernels::gqa_attention_int8_dyn(
            d_qd.ptr, d_ckd.ptr, d_cvd.ptr, d_skd.ptr, d_svd.ptr, d_outd.ptr, d_pos.ptr,
            n_head, n_kv, D, 0, attn_scale, nullptr);
        DevBuf<float> d_outb(static_cast<size_t>(n_head) * D);
        DevBuf<float> d_split(4096);
        batch_ops::gqa_attention_batch_int8_on_device(
            d_qb.ptr, d_ckb.ptr, d_cvb.ptr, d_skb.ptr, d_svb.ptr, d_outb.ptr, pos, 1, n_head,
            n_kv, D, 0, attn_scale, 0, nullptr, d_split.ptr);
        check_cuda(cudaDeviceSynchronize(), "dyn attention sync");
        const auto outd = d_outd.download(), outb = d_outb.download();
        float amax = 0.0f;
        for (size_t i = 0; i < outd.size(); ++i)
            amax = std::max(amax, std::fabs(outd[i] - outb[i]));
        if (amax >= 1e-2f)
            std::fprintf(stderr, "dyn vs batch amax=%g\n", amax);
        CHECK(amax < 1e-2f);

        const auto cvd = d_cvd.download();
        const auto svd = d_svd.download();
        std::vector<float> kd_deq, vd_deq;
        dequantize_cache(ckd, skd, max_pos, n_kv, D, kd_deq);
        dequantize_cache(cvd, svd, max_pos, n_kv, D, vd_deq);
        const auto refd =
            cpu_attention(qd, kd_deq, vd_deq, pos, 1, n_head, n_kv, D, 0, attn_scale);
        float dmax = 0.0f;
        for (size_t i = 0; i < outd.size(); ++i)
            dmax = std::max(dmax, std::fabs(outd[i] - refd[i]));
        if (dmax >= 1e-2f)
            std::fprintf(stderr, "dyn vs ref dmax=%g\n", dmax);
        CHECK(dmax < 1e-2f);

        // head_dim <= 4 must be rejected by INT8 APIs.
        DevBuf<int8_t> d_tiny(1024);
        DevBuf<float> d_tiny_s(1024);
        DevBuf<float> d_tiny_f(4096);
        bool threw_write = false;
        try
        {
            batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr,
                d_tiny.ptr, d_tiny.ptr, d_tiny_s.ptr, d_tiny_s.ptr, 0, 1, 4, 1, 4, eps,
                rope_base, false, 0, nullptr);
        }
        catch (const std::invalid_argument &)
        {
            threw_write = true;
        }
        CHECK(threw_write);
        bool threw_attn = false;
        try
        {
            batch_ops::gqa_attention_batch_int8_on_device(
                d_tiny_f.ptr, d_tiny.ptr, d_tiny.ptr, d_tiny_s.ptr, d_tiny_s.ptr,
                d_tiny_f.ptr, 0, 1, 4, 1, 4, 0, attn_scale, 0, nullptr, nullptr);
        }
        catch (const std::invalid_argument &)
        {
            threw_attn = true;
        }
        CHECK(threw_attn);
        bool threw_dyn = false;
        try
        {
            glimmer_kernels::qk_norm_rope_kv_int8_dyn(
                d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr, d_tiny_f.ptr,
                d_tiny.ptr, d_tiny.ptr, d_tiny_s.ptr, d_tiny_s.ptr, nullptr, 4, 1, 32,
                eps, rope_base, false, nullptr);
        }
        catch (const std::invalid_argument &)
        {
            threw_dyn = true;
        }
        CHECK(threw_dyn);
    }
} // namespace

int main()
{
    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count < 1)
    {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    try
    {
        test_write_quant_matches_fp16();
        test_attention_paths();
        test_dyn_matches_batch_and_invalid_head_dim();
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        ++g_failures;
    }
    std::printf("%s (%d checks, %d failures)\n", g_failures == 0 ? "OK" : "FAILED",
                g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
