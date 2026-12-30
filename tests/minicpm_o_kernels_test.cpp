// Numerical tests for MiniCPM-o custom sm_75 kernels (CPU reference).
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/core/device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace lajilao;
using namespace lajilao::models::minicpm_o;

#define CMALLOC(pp, bytes) LAJILAO_CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(pp), (bytes)))

namespace
{
    int failures = 0;

    void check(bool cond, const char *name)
    {
        if (!cond)
        {
            std::fprintf(stderr, "FAIL: %s\n", name);
            ++failures;
        }
    }

    float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    float siluf_ref(float x) { return x * sigmoidf_ref(x); }

    template <typename T>
    T *upload(const std::vector<T> &v, int device)
    {
        T *ptr = nullptr;
        Device(device).set_current();
        CMALLOC(&ptr, v.size() * sizeof(T));
        LAJILAO_CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T),
                                      cudaMemcpyHostToDevice));
        return ptr;
    }

    template <typename T>
    std::vector<T> download(const T *ptr, size_t n, int device)
    {
        std::vector<T> v(n);
        Device(device).set_current();
        LAJILAO_CUDA_CHECK(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }

    bool close(float a, float b, float tol = 2e-3f, float rtol = 2e-3f)
    {
        const float diff = std::fabs(a - b);
        return diff <= tol + rtol * std::max(std::fabs(a), std::fabs(b));
    }

    void test_rmsnorm(int device, cudaStream_t s)
    {
        const int n = 256;
        std::vector<float> x(n), w(n), ref(n);
        for (int i = 0; i < n; ++i)
        {
            x[i] = std::sin(i * 0.37f) * 1.3f + 0.1f;
            w[i] = 1.0f + 0.05f * std::cos(i * 0.11f);
        }
        float ss = 0.0f;
        for (float v : x)
            ss += v * v;
        const float inv = 1.0f / std::sqrt(ss / n + kEps);
        for (int i = 0; i < n; ++i)
            ref[i] = x[i] * inv * w[i];

        float *dx = upload(x, device), *dw = upload(w, device), *dy = nullptr;
        Device(device).set_current();
        CMALLOC(&dy, n * sizeof(float));
        kernels::rmsnorm_f32(dx, dw, dy, n, kEps, device, s);
        s = nullptr;
        LAJILAO_CUDA_CHECK(cudaStreamSynchronize(0));
        auto got = download(dy, n, device);
        bool ok = true;
        for (int i = 0; i < n; ++i)
            ok = ok && close(got[i], ref[i]);
        check(ok, "rmsnorm_f32");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dy);
    }

    void test_silu_mul(int device)
    {
        const int n = 512;
        std::vector<float> g(n), u(n), ref(n);
        for (int i = 0; i < n; ++i)
        {
            g[i] = std::sin(i * 0.13f) * 2.0f;
            u[i] = std::cos(i * 0.07f);
            ref[i] = siluf_ref(g[i]) * u[i];
        }
        float *dg = upload(g, device), *du = upload(u, device), *dy = nullptr;
        Device(device).set_current();
        CMALLOC(&dy, n * sizeof(float));
        kernels::silu_mul(dg, du, dy, n, device, nullptr);
        auto got = download(dy, n, device);
        bool ok = true;
        for (int i = 0; i < n; ++i)
            ok = ok && close(got[i], ref[i]);
        check(ok, "silu_mul");
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dy);
    }

    void test_gdn(int device)
    {
        std::vector<float> qn(kGdnKeyDim), kn(kGdnKeyDim), conv(kGdnConvDim);
        for (int i = 0; i < kGdnKeyDim; ++i)
        {
            qn[i] = std::sin(i * 0.071f);
            kn[i] = std::cos(i * 0.053f);
        }
        for (int i = 0; i < kGdnConvDim; ++i)
            conv[i] = std::sin(i * 0.021f) * 0.7f;
        std::vector<float> a(kGdnVHeads), dt(kGdnVHeads), beta(kGdnVHeads), alpha(kGdnVHeads);
        for (int i = 0; i < kGdnVHeads; ++i)
        {
            a[i] = -0.2f - 0.01f * i;
            dt[i] = 0.5f;
            beta[i] = 0.1f * (i % 5);
            alpha[i] = 0.05f * (i % 7) - 0.1f;
        }
        std::vector<float> z(kGdnValDim), ssm_norm(kGdnHeadDim);
        for (int i = 0; i < kGdnValDim; ++i)
            z[i] = std::sin(i * 0.031f);
        for (int i = 0; i < kGdnHeadDim; ++i)
            ssm_norm[i] = 1.0f + 0.02f * std::sin(i * 0.2f);

        const size_t state_n = static_cast<size_t>(kGdnVHeads) * kGdnHeadDim * kGdnHeadDim;
        std::vector<float> ref_state(state_n, 0.0f), ref_o(kGdnValDim), ref_out(kGdnValDim);
        for (int h = 0; h < kGdnVHeads; ++h)
        {
            const int kh = h % kGdnKHeads;
            const float b = sigmoidf_ref(beta[h]);
            const float av = alpha[h] + dt[h];
            const float sp = std::log1p(std::exp(av));
            const float decay = std::exp(a[h] * sp);
            for (int col = 0; col < kGdnHeadDim; ++col)
            {
                const size_t base =
                    (static_cast<size_t>(h) * kGdnHeadDim + col) * kGdnHeadDim;
                float kv = 0.0f;
                for (int i = 0; i < kGdnHeadDim; ++i)
                    kv += ref_state[base + i] * kn[kh * kGdnHeadDim + i];
                const float v = conv[2 * kGdnKeyDim + h * kGdnHeadDim + col];
                const float delta = (v - decay * kv) * b;
                float attn = 0.0f;
                for (int i = 0; i < kGdnHeadDim; ++i)
                {
                    ref_state[base + i] = decay * ref_state[base + i] +
                                          kn[kh * kGdnHeadDim + i] * delta;
                    attn += ref_state[base + i] * qn[kh * kGdnHeadDim + i];
                }
                ref_o[h * kGdnHeadDim + col] = attn * 0.08838834764831845f;
            }
            float ss = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d)
                ss += ref_o[h * kGdnHeadDim + d] * ref_o[h * kGdnHeadDim + d];
            const float inv = 1.0f / std::sqrt(ss / kGdnHeadDim + kEps);
            for (int d = 0; d < kGdnHeadDim; ++d)
            {
                const int idx = h * kGdnHeadDim + d;
                ref_out[idx] = ref_o[idx] * inv * ssm_norm[d] * siluf_ref(z[idx]);
            }
        }

        std::vector<float> zero_state(state_n, 0.0f);
        float *dqn = upload(qn, device), *dkn = upload(kn, device), *dconv = upload(conv, device);
        float *da = upload(a, device), *ddt = upload(dt, device), *dbeta = upload(beta, device);
        float *dalpha = upload(alpha, device), *dz = upload(z, device);
        float *dnorm = upload(ssm_norm, device), *dstate = upload(zero_state, device);
        float *dtmp = nullptr, *dout = nullptr;
        Device(device).set_current();
        CMALLOC(&dtmp, kGdnValDim * sizeof(float));
        CMALLOC(&dout, kGdnValDim * sizeof(float));
        kernels::gdn_recurrence(dqn, dkn, dconv, da, ddt, dbeta, dalpha, dstate, dtmp, device,
                                nullptr);
        kernels::gdn_gate_norm(dtmp, dz, dnorm, dout, kEps, device, nullptr);
        auto got_o = download(dtmp, kGdnValDim, device);
        auto got_out = download(dout, kGdnValDim, device);
        auto got_state = download(dstate, state_n, device);
        bool ok_o = true, ok_out = true, ok_s = true;
        for (int i = 0; i < kGdnValDim; ++i)
        {
            ok_o = ok_o && close(got_o[i], ref_o[i], 1e-3f, 2e-3f);
            ok_out = ok_out && close(got_out[i], ref_out[i], 2e-3f, 3e-3f);
        }
        for (size_t i = 0; i < state_n; ++i)
            ok_s = ok_s && close(got_state[i], ref_state[i], 1e-3f, 2e-3f);
        check(ok_o, "gdn_recurrence output");
        check(ok_out, "gdn_gate_norm output");
        check(ok_s, "gdn recurrence state");
        cudaFree(dqn);
        cudaFree(dkn);
        cudaFree(dconv);
        cudaFree(da);
        cudaFree(ddt);
        cudaFree(dbeta);
        cudaFree(dalpha);
        cudaFree(dz);
        cudaFree(dnorm);
        cudaFree(dstate);
        cudaFree(dtmp);
        cudaFree(dout);
    }

    void test_attention(int device)
    {
        std::vector<float> q_norm(kHeadDim), k_norm(kHeadDim);
        for (int i = 0; i < kHeadDim; ++i)
        {
            q_norm[i] = 1.0f + 0.03f * std::sin(i * 0.17f);
            k_norm[i] = 1.0f + 0.04f * std::cos(i * 0.13f);
        }
        std::vector<float> inv_freq(kRopeDim / 2);
        for (int i = 0; i < kRopeDim / 2; ++i)
            inv_freq[i] = std::pow(kRopeTheta, -2.0f * i / kRopeDim);

        const int context = 4;
        const int cache_n = context * kKvHeads * kHeadDim;
        std::vector<float> ref_k(cache_n, 0.0f), ref_v(cache_n, 0.0f);
        float *dqn = upload(q_norm, device), *dkn = upload(k_norm, device);
        float *dinv = upload(inv_freq, device);
        float *dkcache = upload(ref_k, device), *dvcache = upload(ref_v, device);

        std::vector<float> ref_out;
        bool ok = true;
        for (int pos = 0; pos < 3; ++pos)
        {
            std::vector<float> qraw(2 * kHeads * kHeadDim), kraw(kKvHeads * kHeadDim),
                vraw(kKvHeads * kHeadDim);
            for (size_t i = 0; i < qraw.size(); ++i)
                qraw[i] = std::sin(i * 0.011f + pos * 0.7f);
            for (size_t i = 0; i < kraw.size(); ++i)
            {
                kraw[i] = std::cos(i * 0.017f + pos * 0.5f);
                vraw[i] = std::sin(i * 0.023f + pos * 0.3f);
            }
            float *dqraw = upload(qraw, device), *dkraw = upload(kraw, device),
                  *dvraw = upload(vraw, device);
            float *dqout = nullptr, *dgate = nullptr, *dout = nullptr;
            Device(device).set_current();
            CMALLOC(&dqout, kHeads * kHeadDim * sizeof(float));
            CMALLOC(&dgate, kHeads * kHeadDim * sizeof(float));
            CMALLOC(&dout, kHeads * kHeadDim * sizeof(float));
            kernels::attn_q_prepare(dqraw, dqn, dinv, pos, dqout, dgate, kEps, device, nullptr);
            kernels::attn_kv_prepare(dkraw, dvraw, dkn, dinv, pos, dkcache, dvcache, kEps,
                                     device, nullptr);
            kernels::attn_attend(dqout, dgate, dkcache, dvcache, pos, dout, device, nullptr);

            // CPU reference for this position.
            std::vector<float> q_out(kHeads * kHeadDim), gate_sig(kHeads * kHeadDim);
            for (int h = 0; h < kHeads; ++h)
            {
                float ss = 0.0f;
                const float *rq = qraw.data() + h * (2 * kHeadDim);
                for (int d = 0; d < kHeadDim; ++d)
                    ss += rq[d] * rq[d];
                const float inv = 1.0f / std::sqrt(ss / kHeadDim + kEps);
                std::vector<float> qn(kHeadDim);
                for (int d = 0; d < kHeadDim; ++d)
                    qn[d] = rq[d] * inv * q_norm[d];
                for (int d = 0; d < kRopeDim / 2; ++d)
                {
                    const float c = std::cos(pos * inv_freq[d]);
                    const float s = std::sin(pos * inv_freq[d]);
                    const float x0 = qn[d], x1 = qn[d + kRopeDim / 2];
                    qn[d] = x0 * c - x1 * s;
                    qn[d + kRopeDim / 2] = x1 * c + x0 * s;
                }
                for (int d = 0; d < kHeadDim; ++d)
                {
                    q_out[h * kHeadDim + d] = qn[d];
                    gate_sig[h * kHeadDim + d] = sigmoidf_ref(rq[kHeadDim + d]);
                }
            }
            for (int h = 0; h < kKvHeads; ++h)
            {
                float ss = 0.0f;
                const float *rk = kraw.data() + h * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d)
                    ss += rk[d] * rk[d];
                const float inv = 1.0f / std::sqrt(ss / kHeadDim + kEps);
                std::vector<float> kn(kHeadDim);
                for (int d = 0; d < kHeadDim; ++d)
                    kn[d] = rk[d] * inv * k_norm[d];
                for (int d = 0; d < kRopeDim / 2; ++d)
                {
                    const float c = std::cos(pos * inv_freq[d]);
                    const float s = std::sin(pos * inv_freq[d]);
                    const float x0 = kn[d], x1 = kn[d + kRopeDim / 2];
                    kn[d] = x0 * c - x1 * s;
                    kn[d + kRopeDim / 2] = x1 * c + x0 * s;
                }
                for (int d = 0; d < kHeadDim; ++d)
                {
                    const int off = (pos * kKvHeads + h) * kHeadDim + d;
                    ref_k[off] = kn[d];
                    ref_v[off] = vraw[h * kHeadDim + d];
                }
            }
            ref_out.assign(kHeads * kHeadDim, 0.0f);
            for (int h = 0; h < kHeads; ++h)
            {
                const int kvh = h / (kHeads / kKvHeads);
                std::vector<float> logits(pos + 1);
                float mx = -INFINITY;
                for (int p = 0; p <= pos; ++p)
                {
                    float dot = 0.0f;
                    const int kb = (p * kKvHeads + kvh) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d)
                        dot += q_out[h * kHeadDim + d] * ref_k[kb + d];
                    logits[p] = dot * 0.0625f;
                    mx = std::max(mx, logits[p]);
                }
                float sum = 0.0f;
                for (int p = 0; p <= pos; ++p)
                {
                    logits[p] = std::exp(logits[p] - mx);
                    sum += logits[p];
                }
                for (int d = 0; d < kHeadDim; ++d)
                {
                    float acc = 0.0f;
                    for (int p = 0; p <= pos; ++p)
                        acc += logits[p] / sum *
                               ref_v[(p * kKvHeads + kvh) * kHeadDim + d];
                    const int idx = h * kHeadDim + d;
                    ref_out[idx] = acc * gate_sig[idx];
                }
            }
            auto got = download(dout, kHeads * kHeadDim, device);
            for (size_t i = 0; i < got.size(); ++i)
                ok = ok && close(got[i], ref_out[i], 3e-3f, 3e-3f);
            cudaFree(dqraw);
            cudaFree(dkraw);
            cudaFree(dvraw);
            cudaFree(dqout);
            cudaFree(dgate);
            cudaFree(dout);
        }
        check(ok, "gqa attention with partial rope + gate");
        cudaFree(dqn);
        cudaFree(dkn);
        cudaFree(dinv);
        cudaFree(dkcache);
        cudaFree(dvcache);
    }
} // namespace

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
    {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    const int device = 0;
    Device(device).set_current();
    test_rmsnorm(device, nullptr);
    test_silu_mul(device);
    test_gdn(device);
    test_attention(device);
    LAJILAO_CUDA_CHECK(cudaDeviceSynchronize());
    if (failures)
    {
        std::printf("FAILED: %d checks\n", failures);
        return 1;
    }
    std::printf("PASS: MiniCPM-o kernel tests\n");
    return 0;
}
