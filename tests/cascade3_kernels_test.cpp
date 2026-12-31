// Numerical kernel tests for the Cascade-3 sm_75 backend (CPU references).
#include "lajilao/core/device.hpp"
#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"
#include "lajilao/models/qwen4/qwen4_host_dequant.hpp"
#include "../src/models/cascade3/cascade3_host_dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <vector>

using namespace lajilao::models::cascade3;
using lajilao::models::cascade3::kernels::Q81;

namespace
{
    int g_failures = 0;

    void check(bool ok, const std::string &what)
    {
        if (!ok)
        {
            std::printf("FAIL: %s\n", what.c_str());
            ++g_failures;
        }
    }

    bool close_enough(float a, float b, float tol)
    {
        const float diff = fabsf(a - b);
        return diff <= tol * (1.0f + fmaxf(fabsf(a), fabsf(b)));
    }

    uint16_t make_f16(float v) { return lajilao::models::qwen4::host_dequant::float_to_half(v); }

    void encode_q5_block(const std::vector<int> &q, float d, uint8_t *out)
    {
        const uint16_t db = make_f16(d);
        std::memcpy(out, &db, 2);
        uint32_t qh = 0;
        for (int i = 0; i < 32; ++i)
            if (q[i] & 16)
                qh |= (1u << i);
        std::memcpy(out + 2, &qh, 4);
        for (int j = 0; j < 16; ++j)
            out[6 + j] = static_cast<uint8_t>((q[j] & 15) | ((q[j + 16] & 15) << 4));
    }

    void encode_q8_block(const std::vector<int> &q, float d, uint8_t *out)
    {
        const uint16_t db = make_f16(d);
        std::memcpy(out, &db, 2);
        for (int i = 0; i < 32; ++i)
            out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q[i]));
    }

    // Quantize vector to Q8_1 blocks exactly like write_q8_block_from_warp.
    void quantize_q81_cpu(const std::vector<float> &x, std::vector<Q81> &out)
    {
        const int nb = static_cast<int>(x.size() / 32);
        out.assign(static_cast<size_t>(nb), Q81{});
        for (int b = 0; b < nb; ++b)
        {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
                amax = fmaxf(amax, fabsf(x[b * 32 + i]));
            const float d = amax / 127.0f;
            int sum = 0;
            for (int i = 0; i < 32; ++i)
            {
                int q = 0;
                if (amax > 0.0f && d != 0.0f)
                {
                    q = static_cast<int>(rintf(x[b * 32 + i] / d));
                    if (q < -127)
                        q = -127;
                    if (q > 127)
                        q = 127;
                }
                out[static_cast<size_t>(b)].qs[i] = static_cast<int8_t>(q);
                sum += q;
            }
            out[static_cast<size_t>(b)].d = make_f16(d);
            out[static_cast<size_t>(b)].s = make_f16(d * static_cast<float>(sum));
        }
    }

    void test_host_dequant()
    {
        std::vector<int> q5(32);
        for (int i = 0; i < 32; ++i)
            q5[i] = (i * 7) % 32;
        uint8_t blk5[22];
        encode_q5_block(q5, 0.125f, blk5);
        float out5[32];
        lajilao::models::qwen4::host_dequant::q5_0_row(blk5, 32, out5);
        for (int i = 0; i < 32; ++i)
            check(close_enough(out5[i], 0.125f * static_cast<float>(q5[i] - 16), 1e-4f),
                  "host q5_0 dequant element " + std::to_string(i));

        std::vector<int> q8(32);
        for (int i = 0; i < 32; ++i)
            q8[i] = (i * 13) % 200 - 100;
        uint8_t blk8[34];
        encode_q8_block(q8, 0.5f, blk8);
        float out8[32];
        lajilao::models::qwen4::host_dequant::q8_0_row(blk8, 32, out8);
        for (int i = 0; i < 32; ++i)
            check(close_enough(out8[i], 0.5f * static_cast<float>(q8[i]), 1e-4f),
                  "host q8_0 dequant element " + std::to_string(i));
    }

    template <int Quant>
    void test_gemv_quant()
    {
        constexpr int K = 64;
        constexpr int N = 8;
        constexpr int nb = K / 32;
        std::mt19937 rng(1234 + Quant);
        std::vector<float> w_deq(static_cast<size_t>(K * N));
        std::vector<uint8_t> w_raw(static_cast<size_t>(N * nb * (Quant == 6 ? 22 : 34)));
        for (int r = 0; r < N; ++r)
        {
            for (int b = 0; b < nb; ++b)
            {
                std::vector<int> q(32);
                for (int i = 0; i < 32; ++i)
                {
                    const int v = static_cast<int>(rng() % 32);
                    q[i] = Quant == 6 ? v : (v - 16);
                    const int signed_q = Quant == 6 ? (v - 16) : (v - 16);
                    w_deq[static_cast<size_t>(r * K + b * 32 + i)] =
                        0.25f * static_cast<float>(signed_q);
                }
                uint8_t *dst = w_raw.data() +
                               static_cast<size_t>(r * nb + b) * (Quant == 6 ? 22 : 34);
                if constexpr (Quant == 6)
                    encode_q5_block(q, 0.25f, dst);
                else
                    encode_q8_block(q, 0.25f, dst);
            }
        }
        std::vector<float> x(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i)
            x[static_cast<size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 50.0f;
        std::vector<Q81> xq_cpu;
        quantize_q81_cpu(x, xq_cpu);
        std::vector<float> x_deq(static_cast<size_t>(K));
        for (int b = 0; b < nb; ++b)
        {
            const float d = lajilao::models::qwen4::host_dequant::half_to_float(
                xq_cpu[static_cast<size_t>(b)].d);
            for (int i = 0; i < 32; ++i)
                x_deq[static_cast<size_t>(b * 32 + i)] =
                    d * static_cast<float>(xq_cpu[static_cast<size_t>(b)].qs[i]);
        }
        std::vector<float> ref(static_cast<size_t>(N));
        for (int r = 0; r < N; ++r)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += w_deq[static_cast<size_t>(r * K + k)] * x_deq[static_cast<size_t>(k)];
            ref[static_cast<size_t>(r)] = acc;
        }

        lajilao::DeviceBuffer d_w(0, w_raw.size());
        d_w.copy_from_host(w_raw.data(), w_raw.size());
        lajilao::DeviceBuffer d_x(0, xq_cpu.size() * sizeof(Q81));
        d_x.copy_from_host(xq_cpu.data(), xq_cpu.size() * sizeof(Q81));
        lajilao::DeviceBuffer d_y(0, static_cast<size_t>(N) * sizeof(float));
        if constexpr (Quant == 6)
            kernels::gemv_q5_0(d_w.data(), d_x.as<Q81>(), d_y.as<float>(), K, N, 0, nullptr);
        else
            kernels::gemv_q8_0_raw(d_w.data(), d_x.as<Q81>(), d_y.as<float>(), K, N, 0, nullptr);
        std::vector<float> got(static_cast<size_t>(N));
        d_y.copy_to_host(got.data(), got.size() * sizeof(float));
        for (int r = 0; r < N; ++r)
            check(close_enough(got[static_cast<size_t>(r)], ref[static_cast<size_t>(r)], 2e-3f),
                  "gemv quant " + std::to_string(Quant) + " row " + std::to_string(r));
    }

    void test_elementwise()
    {
        const int n = kHidden;
        std::vector<float> x(static_cast<size_t>(n)), w(static_cast<size_t>(n));
        std::mt19937 rng(77);
        for (int i = 0; i < n; ++i)
        {
            x[static_cast<size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 500.0f;
            w[static_cast<size_t>(i)] = 0.5f + static_cast<float>(rng() % 1001) / 1000.0f;
        }
        float ss = 0.0f;
        for (float v : x)
            ss += v * v;
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + kEps);
        lajilao::DeviceBuffer dx(0, static_cast<size_t>(n) * sizeof(float));
        lajilao::DeviceBuffer dw(0, static_cast<size_t>(n) * sizeof(float));
        lajilao::DeviceBuffer dy(0, static_cast<size_t>(n) * sizeof(float));
        dx.copy_from_host(x.data(), x.size() * sizeof(float));
        dw.copy_from_host(w.data(), w.size() * sizeof(float));
        kernels::rmsnorm_f32(dx.as<float>(), dw.as<float>(), dy.as<float>(), n, kEps, 0, nullptr);
        std::vector<float> y(static_cast<size_t>(n));
        dy.copy_to_host(y.data(), y.size() * sizeof(float));
        for (int i = 0; i < n; ++i)
            check(close_enough(y[static_cast<size_t>(i)], x[static_cast<size_t>(i)] * inv * w[static_cast<size_t>(i)], 1e-4f),
                  "rmsnorm element " + std::to_string(i));

        std::vector<float> delta(static_cast<size_t>(n), 1.5f);
        lajilao::DeviceBuffer dd(0, static_cast<size_t>(n) * sizeof(float));
        dd.copy_from_host(delta.data(), delta.size() * sizeof(float));
        kernels::residual_add(dx.as<float>(), dd.as<float>(), n, 0, nullptr);
        std::vector<float> h(static_cast<size_t>(n));
        dx.copy_to_host(h.data(), h.size() * sizeof(float));
        for (int i = 0; i < n; ++i)
            check(close_enough(h[static_cast<size_t>(i)], x[static_cast<size_t>(i)] + 1.5f, 1e-5f),
                  "residual_add element " + std::to_string(i));
    }

    void test_router()
    {
        const int K = kHidden;
        const int N = kExperts;
        std::mt19937 rng(99);
        std::vector<float> w(static_cast<size_t>(K * N));
        std::vector<float> x(static_cast<size_t>(K));
        std::vector<float> bias(static_cast<size_t>(N));
        for (auto &v : w)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        for (auto &v : x)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        for (auto &v : bias)
            v = static_cast<float>(static_cast<int>(rng() % 101) - 50) / 100.0f;
        lajilao::DeviceBuffer dw(0, w.size() * sizeof(float));
        lajilao::DeviceBuffer dx(0, x.size() * sizeof(float));
        lajilao::DeviceBuffer db(0, bias.size() * sizeof(float));
        lajilao::DeviceBuffer dl(0, static_cast<size_t>(N) * sizeof(float));
        lajilao::DeviceBuffer dids(0, kTopK * sizeof(int32_t));
        lajilao::DeviceBuffer dwts(0, kTopK * sizeof(float));
        dw.copy_from_host(w.data(), w.size() * sizeof(float));
        dx.copy_from_host(x.data(), x.size() * sizeof(float));
        db.copy_from_host(bias.data(), bias.size() * sizeof(float));
        kernels::router_logits_f32(dw.as<float>(), dx.as<float>(), dl.as<float>(), K, N, 0, nullptr);
        kernels::router_topk(dl.as<float>(), db.as<float>(), N, kTopK, kRoutedScale, 1, dids.as<int32_t>(),
                             dwts.as<float>(), 0, nullptr);
        std::vector<float> logits(static_cast<size_t>(N));
        dl.copy_to_host(logits.data(), logits.size() * sizeof(float));
        std::vector<int32_t> ids(static_cast<size_t>(kTopK));
        std::vector<float> wts(static_cast<size_t>(kTopK));
        dids.copy_to_host(ids.data(), ids.size() * sizeof(int32_t));
        dwts.copy_to_host(wts.data(), wts.size() * sizeof(float));

        std::vector<float> scores(static_cast<size_t>(N));
        for (int e = 0; e < N; ++e)
        {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += w[static_cast<size_t>(e * K + k)] * x[static_cast<size_t>(k)];
            check(close_enough(logits[static_cast<size_t>(e)], acc, 1e-4f),
                  "router logit " + std::to_string(e));
            scores[static_cast<size_t>(e)] = 1.0f / (1.0f + expf(-acc));
        }
        std::vector<float> sel(static_cast<size_t>(N));
        for (int e = 0; e < N; ++e)
            sel[static_cast<size_t>(e)] = scores[static_cast<size_t>(e)] + bias[static_cast<size_t>(e)];
        float sum = 0.0f;
        std::vector<int32_t> ref_ids;
        std::vector<float> ref_w;
        for (int k = 0; k < kTopK; ++k)
        {
            int best = 0;
            for (int e = 1; e < N; ++e)
                if (sel[static_cast<size_t>(e)] > sel[static_cast<size_t>(best)])
                    best = e;
            check(ids[static_cast<size_t>(k)] == best, "router topk id " + std::to_string(k));
            ref_ids.push_back(best);
            ref_w.push_back(scores[static_cast<size_t>(best)]);
            sum += scores[static_cast<size_t>(best)];
            sel[static_cast<size_t>(best)] = -INFINITY;
        }
        for (int k = 0; k < kTopK; ++k)
            check(close_enough(wts[static_cast<size_t>(k)],
                               ref_w[static_cast<size_t>(k)] * kRoutedScale / (sum + 1e-20f), 1e-4f),
                  "router topk weight " + std::to_string(k));
    }

    void test_mamba_step()
    {
        std::mt19937 rng(555);
        const int conv_dim = kMambaConvDim;
        std::vector<float> conv_w(static_cast<size_t>(conv_dim * 4));
        std::vector<float> conv_b(static_cast<size_t>(conv_dim));
        std::vector<float> xbc(static_cast<size_t>(conv_dim));
        for (auto &v : conv_w)
            v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
        for (auto &v : conv_b)
            v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
        for (auto &v : xbc)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 100.0f;
        lajilao::DeviceBuffer dw(0, conv_w.size() * sizeof(float));
        lajilao::DeviceBuffer db(0, conv_b.size() * sizeof(float));
        lajilao::DeviceBuffer dx(0, xbc.size() * sizeof(float));
        lajilao::DeviceBuffer dhist(0, 3 * static_cast<size_t>(conv_dim) * sizeof(float));
        lajilao::DeviceBuffer dout(0, static_cast<size_t>(conv_dim) * sizeof(float));
        dw.copy_from_host(conv_w.data(), conv_w.size() * sizeof(float));
        db.copy_from_host(conv_b.data(), conv_b.size() * sizeof(float));
        dx.copy_from_host(xbc.data(), xbc.size() * sizeof(float));
        dhist.memset_zero(nullptr);
        kernels::mamba_conv_step(dx.as<float>(), dw.as<float>(), db.as<float>(), dhist.as<float>(),
                                 dout.as<float>(), conv_dim, 0, nullptr);
        std::vector<float> out(static_cast<size_t>(conv_dim));
        dout.copy_to_host(out.data(), out.size() * sizeof(float));
        for (int ch = 0; ch < conv_dim; ++ch)
        {
            const float v = conv_w[ch * 4 + 3] * xbc[static_cast<size_t>(ch)] +
                            conv_b[static_cast<size_t>(ch)];
            const float ref = v / (1.0f + expf(-v));
            check(close_enough(out[static_cast<size_t>(ch)], ref, 1e-4f),
                  "mamba conv element " + std::to_string(ch));
        }

        // SSM step: one token from zero state.
        std::vector<float> z(static_cast<size_t>(kMambaInner));
        for (auto &v : z)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 100.0f;
        const int conv_rand = kMambaConvDim;
        std::vector<float> conv_out(static_cast<size_t>(conv_rand));
        for (auto &v : conv_out)
            v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
        std::vector<float> dt_raw(static_cast<size_t>(kMambaHeads));
        std::vector<float> dt_bias(static_cast<size_t>(kMambaHeads));
        std::vector<float> ssm_a(static_cast<size_t>(kMambaHeads));
        std::vector<float> ssm_d(static_cast<size_t>(kMambaHeads));
        for (int h = 0; h < kMambaHeads; ++h)
        {
            dt_raw[static_cast<size_t>(h)] = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
            dt_bias[static_cast<size_t>(h)] = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
            ssm_a[static_cast<size_t>(h)] = -0.5f - static_cast<float>(rng() % 100) / 50.0f;
            ssm_d[static_cast<size_t>(h)] = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
        }
        lajilao::DeviceBuffer dz(0, z.size() * sizeof(float));
        lajilao::DeviceBuffer dco(0, conv_out.size() * sizeof(float));
        lajilao::DeviceBuffer ddr(0, dt_raw.size() * sizeof(float));
        lajilao::DeviceBuffer ddb(0, dt_bias.size() * sizeof(float));
        lajilao::DeviceBuffer da(0, ssm_a.size() * sizeof(float));
        lajilao::DeviceBuffer dd(0, ssm_d.size() * sizeof(float));
        lajilao::DeviceBuffer dst(0, static_cast<size_t>(kMambaHeads) * kMambaState * kMambaHeadDim * sizeof(float));
        lajilao::DeviceBuffer dyraw(0, static_cast<size_t>(kMambaInner) * sizeof(float));
        dz.copy_from_host(z.data(), z.size() * sizeof(float));
        dco.copy_from_host(conv_out.data(), conv_out.size() * sizeof(float));
        ddr.copy_from_host(dt_raw.data(), dt_raw.size() * sizeof(float));
        ddb.copy_from_host(dt_bias.data(), dt_bias.size() * sizeof(float));
        da.copy_from_host(ssm_a.data(), ssm_a.size() * sizeof(float));
        dd.copy_from_host(ssm_d.data(), ssm_d.size() * sizeof(float));
        dst.memset_zero(nullptr);
        kernels::mamba_ssm_step(dco.as<float>(), dz.as<float>(), ddr.as<float>(), ddb.as<float>(),
                                da.as<float>(), dd.as<float>(), dst.as<float>(),
                                dyraw.as<float>(), 0, nullptr);
        std::vector<float> yraw(static_cast<size_t>(kMambaInner));
        dyraw.copy_to_host(yraw.data(), yraw.size() * sizeof(float));
        std::vector<float> ref_state(static_cast<size_t>(kMambaHeads) * kMambaState * kMambaHeadDim, 0.0f);
        std::vector<float> ref_yraw(static_cast<size_t>(kMambaInner), 0.0f);
        for (int h = 0; h < kMambaHeads; ++h)
        {
            const float pre = dt_raw[static_cast<size_t>(h)] + dt_bias[static_cast<size_t>(h)];
            const float dt = pre > 20.0f ? pre : log1pf(expf(pre));
            const float dA = expf(dt * ssm_a[static_cast<size_t>(h)]);
            const int g = h / (kMambaHeads / kMambaGroups);
            const float *B = conv_out.data() + kMambaInner + g * kMambaState;
            const float *C = conv_out.data() + kMambaInner + kMambaGroups * kMambaState + g * kMambaState;
            for (int d = 0; d < kMambaHeadDim; ++d)
            {
                const float xv = conv_out[static_cast<size_t>(h * kMambaHeadDim + d)];
                float ysum = 0.0f;
                for (int n = 0; n < kMambaState; ++n)
                {
                    const size_t idx = (static_cast<size_t>(h) * kMambaState + n) * kMambaHeadDim + d;
                    const float s = dA * ref_state[idx] + dt * xv * B[n];
                    ref_state[idx] = s;
                    ysum += s * C[n];
                }
                ref_yraw[static_cast<size_t>(h * kMambaHeadDim + d)] =
                    ysum + ssm_d[static_cast<size_t>(h)] * xv;
            }
        }
        for (int i = 0; i < kMambaInner; ++i)
            check(close_enough(yraw[static_cast<size_t>(i)], ref_yraw[static_cast<size_t>(i)], 2e-4f),
                  "mamba ssm yraw " + std::to_string(i));
        std::vector<float> state(static_cast<size_t>(kMambaHeads) * kMambaState * kMambaHeadDim);
        dst.copy_to_host(state.data(), state.size() * sizeof(float));
        for (size_t i = 0; i < state.size(); i += 97)
            check(close_enough(state[i], ref_state[i], 2e-4f), "mamba ssm state " + std::to_string(i));

        // Gated grouped RMSNorm.
        std::vector<float> ssm_norm(static_cast<size_t>(kMambaInner));
        for (auto &v : ssm_norm)
            v = 0.5f + static_cast<float>(rng() % 101) / 100.0f;
        lajilao::DeviceBuffer dn(0, ssm_norm.size() * sizeof(float));
        lajilao::DeviceBuffer dm(0, static_cast<size_t>(kMambaInner) * sizeof(float));
        dn.copy_from_host(ssm_norm.data(), ssm_norm.size() * sizeof(float));
        kernels::mamba_gated_norm(dyraw.as<float>(), dz.as<float>(), dn.as<float>(),
                                  dm.as<float>(), kMambaInner / kMambaGroups, kMambaGroups,
                                  kEps, 0, nullptr);
        std::vector<float> mixer(static_cast<size_t>(kMambaInner));
        dm.copy_to_host(mixer.data(), mixer.size() * sizeof(float));
        const int group_size = kMambaInner / kMambaGroups;
        for (int g = 0; g < kMambaGroups; ++g)
        {
            std::vector<float> gated(static_cast<size_t>(group_size));
            float ss = 0.0f;
            for (int i = 0; i < group_size; ++i)
            {
                const size_t idx = static_cast<size_t>(g * group_size + i);
                const float zv = z[idx];
                const float sv = zv / (1.0f + expf(-zv));
                gated[static_cast<size_t>(i)] = ref_yraw[idx] * sv;
                ss += gated[static_cast<size_t>(i)] * gated[static_cast<size_t>(i)];
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(group_size) + kEps);
            for (int i = 0; i < group_size; ++i)
            {
                const size_t idx = static_cast<size_t>(g * group_size + i);
                check(close_enough(mixer[idx], gated[static_cast<size_t>(i)] * inv * ssm_norm[idx], 1e-4f),
                      "mamba gated norm " + std::to_string(idx));
            }
        }
    }

    void test_attention()
    {
        const int pos = 3;
        const int context = 4;
        std::mt19937 rng(888);
        std::vector<float> q(static_cast<size_t>(kAttnDim));
        std::vector<float> k_cache(static_cast<size_t>(context * kKvDim));
        std::vector<float> v_cache(static_cast<size_t>(context * kKvDim));
        for (auto &v : q)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        for (auto &v : k_cache)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        for (auto &v : v_cache)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        lajilao::DeviceBuffer dq(0, q.size() * sizeof(float));
        lajilao::DeviceBuffer dk(0, k_cache.size() * sizeof(float));
        lajilao::DeviceBuffer dv(0, v_cache.size() * sizeof(float));
        lajilao::DeviceBuffer dout(0, static_cast<size_t>(kAttnDim) * sizeof(float));
        dq.copy_from_host(q.data(), q.size() * sizeof(float));
        dk.copy_from_host(k_cache.data(), k_cache.size() * sizeof(float));
        dv.copy_from_host(v_cache.data(), v_cache.size() * sizeof(float));
        kernels::attn_attend_nope(dq.as<float>(), dk.as<float>(), dv.as<float>(), pos,
                                  dout.as<float>(), 0, nullptr);
        std::vector<float> out(static_cast<size_t>(kAttnDim));
        dout.copy_to_host(out.data(), out.size() * sizeof(float));
        const float scale = 1.0f / std::sqrt(static_cast<float>(kAttnHeadDim));
        for (int h = 0; h < kAttnHeads; ++h)
        {
            const int kvh = h / (kAttnHeads / kAttnKvHeads);
            std::vector<float> scores(static_cast<size_t>(pos + 1));
            float mx = -INFINITY;
            for (int t = 0; t <= pos; ++t)
            {
                float dot = 0.0f;
                for (int d = 0; d < kAttnHeadDim; ++d)
                    dot += q[static_cast<size_t>(h * kAttnHeadDim + d)] *
                           k_cache[static_cast<size_t>(t * kKvDim + kvh * kAttnHeadDim + d)];
                scores[static_cast<size_t>(t)] = dot * scale;
                mx = fmaxf(mx, scores[static_cast<size_t>(t)]);
            }
            float sum = 0.0f;
            for (float &s : scores)
            {
                s = expf(s - mx);
                sum += s;
            }
            for (int d = 0; d < kAttnHeadDim; ++d)
            {
                float acc = 0.0f;
                for (int t = 0; t <= pos; ++t)
                    acc += scores[static_cast<size_t>(t)] *
                           v_cache[static_cast<size_t>(t * kKvDim + kvh * kAttnHeadDim + d)];
                check(close_enough(out[static_cast<size_t>(h * kAttnHeadDim + d)] * sum, acc, 1e-4f),
                      "attention head " + std::to_string(h) + " dim " + std::to_string(d));
            }
        }
        // Split-key GQA attention vs the reference warp-per-head decode kernel.
        {
            const int big_pos = 70;
            const int big_ctx = big_pos + 1;
            std::vector<float> kbig(static_cast<size_t>(big_ctx) * kKvDim);
            std::vector<float> vbig(static_cast<size_t>(big_ctx) * kKvDim);
            std::vector<float> qbig(static_cast<size_t>(kAttnDim));
            for (auto &v : kbig)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            for (auto &v : vbig)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            for (auto &v : qbig)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            lajilao::DeviceBuffer dkb(0, kbig.size() * 4), dvb(0, vbig.size() * 4),
                dqb(0, qbig.size() * 4);
            dkb.copy_from_host(kbig.data(), kbig.size() * 4);
            dvb.copy_from_host(vbig.data(), vbig.size() * 4);
            dqb.copy_from_host(qbig.data(), qbig.size() * 4);
            lajilao::DeviceBuffer out_ref(0, static_cast<size_t>(kAttnDim) * 4),
                out_split(0, static_cast<size_t>(kAttnDim) * 4);
            lajilao::DeviceBuffer partial(0, static_cast<size_t>(kAttnDecodeSplits) *
                                                 kAttnHeads * kAttnPartialStride * 4);
            kernels::attn_attend_nope(dqb.as<float>(), dkb.as<float>(), dvb.as<float>(),
                                      big_pos, out_ref.as<float>(), 0, nullptr);
            kernels::attn_attend_nope_split(
                dqb.as<float>(), dkb.as<float>(), dvb.as<float>(), nullptr, big_pos,
                partial.as<float>(), out_split.as<float>(), 0, nullptr);
            std::vector<float> ref_big(static_cast<size_t>(kAttnDim));
            std::vector<float> split_big(static_cast<size_t>(kAttnDim));
            out_ref.copy_to_host(ref_big.data(), ref_big.size() * 4);
            out_split.copy_to_host(split_big.data(), split_big.size() * 4);
            for (size_t i = 0; i < ref_big.size(); i += 3)
                check(close_enough(split_big[i], ref_big[i], 3e-3f),
                      "split attention pos70 i=" + std::to_string(i));
        }

        // write_kv at pos=3 overwrites slot 3.
        std::vector<float> kraw(static_cast<size_t>(kKvDim)), vraw(static_cast<size_t>(kKvDim));
        for (auto &v : kraw)
            v = 1.25f;
        for (auto &v : vraw)
            v = -0.75f;
        lajilao::DeviceBuffer dkr(0, kraw.size() * sizeof(float));
        lajilao::DeviceBuffer dvr(0, vraw.size() * sizeof(float));
        dkr.copy_from_host(kraw.data(), kraw.size() * sizeof(float));
        dvr.copy_from_host(vraw.data(), vraw.size() * sizeof(float));
        kernels::attn_write_kv(dkr.as<float>(), dvr.as<float>(), dk.as<float>(), dv.as<float>(),
                               pos, 0, nullptr);
        std::vector<float> k2(static_cast<size_t>(context * kKvDim));
        dk.copy_to_host(k2.data(), k2.size() * sizeof(float));
        for (int i = 0; i < kKvDim; ++i)
        {
            check(close_enough(k2[static_cast<size_t>(pos * kKvDim + i)], 1.25f, 1e-5f),
                  "attn write_kv " + std::to_string(i));
        }
    }

    void test_prefill_kernels()
    {
        std::mt19937 rng(31415);
        // dequant_to_f16: Q5_0 / Q8_0 / Q4_K / Q5_K vs CPU references.
        {
            const int nblocks = 64;
            std::vector<uint8_t> q5_raw(static_cast<size_t>(nblocks) * 22);
            std::vector<uint8_t> q8_raw(static_cast<size_t>(nblocks) * 34);
            for (int b = 0; b < nblocks; ++b)
            {
                std::vector<int> q(32);
                for (int i = 0; i < 32; ++i)
                    q[i] = static_cast<int>(rng() % 32);
                encode_q5_block(q, 0.0625f, q5_raw.data() + b * 22);
                for (int i = 0; i < 32; ++i)
                    q[i] = static_cast<int>(rng() % 255) - 127;
                encode_q8_block(q, 0.03125f, q8_raw.data() + b * 34);
            }
            lajilao::DeviceBuffer d5(0, q5_raw.size()), d8(0, q8_raw.size());
            lajilao::DeviceBuffer out5(0, static_cast<size_t>(nblocks) * 32 * 2);
            lajilao::DeviceBuffer out8(0, static_cast<size_t>(nblocks) * 32 * 2);
            d5.copy_from_host(q5_raw.data(), q5_raw.size());
            d8.copy_from_host(q8_raw.data(), q8_raw.size());
            kernels::dequant_to_f16(6, d5.data(), out5.as<uint16_t>(),
                                    static_cast<int64_t>(nblocks) * 32, 0, nullptr);
            kernels::dequant_to_f16(8, d8.data(), out8.as<uint16_t>(),
                                    static_cast<int64_t>(nblocks) * 32, 0, nullptr);
            std::vector<uint16_t> h5(static_cast<size_t>(nblocks) * 32);
            std::vector<uint16_t> h8(static_cast<size_t>(nblocks) * 32);
            out5.copy_to_host(h5.data(), h5.size() * 2);
            out8.copy_to_host(h8.data(), h8.size() * 2);
            std::vector<float> ref(static_cast<size_t>(nblocks) * 32);
            lajilao::models::qwen4::host_dequant::q5_0_row(
                q5_raw.data(), nblocks * 32, ref.data());
            for (size_t i = 0; i < ref.size(); ++i)
                check(close_enough(lajilao::models::qwen4::host_dequant::half_to_float(h5[i]),
                                   ref[i], 2e-3f),
                      "dequant q5_0 f16 " + std::to_string(i));
            lajilao::models::qwen4::host_dequant::q8_0_row(
                q8_raw.data(), nblocks * 32, ref.data());
            for (size_t i = 0; i < ref.size(); ++i)
                check(close_enough(lajilao::models::qwen4::host_dequant::half_to_float(h8[i]),
                                   ref[i], 2e-3f),
                      "dequant q8_0 f16 " + std::to_string(i));
        }
        {
            const int nblocks = 4;
            std::vector<uint8_t> q4_raw(static_cast<size_t>(nblocks) * 144);
            std::vector<uint8_t> q5k_raw(static_cast<size_t>(nblocks) * 176);
            for (int b = 0; b < nblocks; ++b)
            {
                for (int i = 0; i < 144; ++i)
                    q4_raw[b * 144 + i] = static_cast<uint8_t>(rng());
                for (int i = 0; i < 176; ++i)
                    q5k_raw[b * 176 + i] = static_cast<uint8_t>(rng());
                // Keep half scales sane (small values, not NaN).
                const uint16_t d = make_f16(0.01f);
                const uint16_t dm = make_f16(0.005f);
                std::memcpy(q4_raw.data() + b * 144, &d, 2);
                std::memcpy(q4_raw.data() + b * 144 + 2, &dm, 2);
                std::memcpy(q5k_raw.data() + b * 176, &d, 2);
                std::memcpy(q5k_raw.data() + b * 176 + 2, &dm, 2);
            }
            lajilao::DeviceBuffer d4(0, q4_raw.size()), d5k(0, q5k_raw.size());
            lajilao::DeviceBuffer o4(0, static_cast<size_t>(nblocks) * 256 * 2);
            lajilao::DeviceBuffer o5k(0, static_cast<size_t>(nblocks) * 256 * 2);
            d4.copy_from_host(q4_raw.data(), q4_raw.size());
            d5k.copy_from_host(q5k_raw.data(), q5k_raw.size());
            kernels::dequant_to_f16(12, d4.data(), o4.as<uint16_t>(),
                                    static_cast<int64_t>(nblocks) * 256, 0, nullptr);
            kernels::dequant_to_f16(13, d5k.data(), o5k.as<uint16_t>(),
                                    static_cast<int64_t>(nblocks) * 256, 0, nullptr);
            std::vector<uint16_t> h4(static_cast<size_t>(nblocks) * 256);
            std::vector<uint16_t> h5k(static_cast<size_t>(nblocks) * 256);
            o4.copy_to_host(h4.data(), h4.size() * 2);
            o5k.copy_to_host(h5k.data(), h5k.size() * 2);
            std::vector<float> ref4(static_cast<size_t>(nblocks) * 256);
            lajilao::models::cascade3::host_dequant::q4_k_row(q4_raw.data(), ref4.data(),
                                                              nblocks * 256);
            for (size_t i = 0; i < ref4.size(); ++i)
                check(close_enough(lajilao::models::qwen4::host_dequant::half_to_float(h4[i]),
                                   ref4[i], 3e-3f),
                      "dequant q4_k f16 " + std::to_string(i));
            // CPU Q5_K reference.
            for (int b = 0; b < nblocks; ++b)
            {
                const uint8_t *blk = q5k_raw.data() + b * 176;
                const float d = lajilao::models::qwen4::host_dequant::half_to_float(
                    static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                const float dm = lajilao::models::qwen4::host_dequant::half_to_float(
                    static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
                const uint8_t *scales = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *qs = blk + 48;
                for (int i = 0; i < 256; ++i)
                {
                    const int g = i / 64;
                    const int rem = i % 64;
                    const int hi = rem >= 32 ? 1 : 0;
                    const int l = rem % 32;
                    const int sub = g * 2 + hi;
                    uint8_t sc = 0, mn = 0;
                    if (sub < 4)
                    {
                        sc = scales[sub] & 63u;
                        mn = scales[sub + 4] & 63u;
                    }
                    else
                    {
                        sc = static_cast<uint8_t>((scales[sub + 4] & 0x0Fu) |
                                                  ((scales[sub - 4] >> 6) << 4));
                        mn = static_cast<uint8_t>((scales[sub + 4] >> 4) |
                                                  ((scales[sub] >> 6) << 4));
                    }
                    const uint8_t ql = qs[g * 32 + l];
                    int q = hi ? (ql >> 4) : (ql & 0x0F);
                    if (qh[l] & static_cast<uint8_t>(1u << (2 * g + hi)))
                        q += 16;
                    const float val = d * static_cast<float>(sc) * static_cast<float>(q) -
                                      dm * static_cast<float>(mn);
                    check(close_enough(
                              lajilao::models::qwen4::host_dequant::half_to_float(
                                  h5k[static_cast<size_t>(b) * 256 + i]),
                              val, 3e-3f),
                          "dequant q5_k f16 " + std::to_string(b) + ":" + std::to_string(i));
                }
            }
        }

        // Batched Mamba conv/scan/gated norm vs decode-step kernels over T=3.
        {
            const int T = 17;
            std::vector<float> proj(static_cast<size_t>(T) * kMambaProj);
            for (auto &v : proj)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 100.0f;
            std::vector<float> conv_w(static_cast<size_t>(kMambaConvDim * 4));
            std::vector<float> conv_b(static_cast<size_t>(kMambaConvDim));
            for (auto &v : conv_w)
                v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
            for (auto &v : conv_b)
                v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
            std::vector<float> dt_bias(static_cast<size_t>(kMambaHeads));
            std::vector<float> ssm_a(static_cast<size_t>(kMambaHeads));
            std::vector<float> ssm_d(static_cast<size_t>(kMambaHeads));
            for (int h = 0; h < kMambaHeads; ++h)
            {
                dt_bias[static_cast<size_t>(h)] =
                    static_cast<float>(static_cast<int>(rng() % 201) - 100) / 200.0f;
                ssm_a[static_cast<size_t>(h)] = -0.5f - static_cast<float>(rng() % 100) / 50.0f;
                ssm_d[static_cast<size_t>(h)] =
                    static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
            }
            std::vector<float> ssm_norm(static_cast<size_t>(kMambaInner));
            for (auto &v : ssm_norm)
                v = 0.5f + static_cast<float>(rng() % 101) / 100.0f;
            std::vector<float> z(static_cast<size_t>(T) * kMambaProj);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < kMambaInner; ++i)
                    z[static_cast<size_t>(t) * kMambaProj + i] =
                        static_cast<float>(static_cast<int>(rng() % 401) - 200) / 100.0f;

            lajilao::DeviceBuffer dproj(0, proj.size() * 4), dcw(0, conv_w.size() * 4),
                dcb(0, conv_b.size() * 4), ddtb(0, dt_bias.size() * 4),
                da(0, ssm_a.size() * 4), dd(0, ssm_d.size() * 4),
                dsn(0, ssm_norm.size() * 4), dz(0, z.size() * 4);
            dproj.copy_from_host(proj.data(), proj.size() * 4);
            dcw.copy_from_host(conv_w.data(), conv_w.size() * 4);
            dcb.copy_from_host(conv_b.data(), conv_b.size() * 4);
            ddtb.copy_from_host(dt_bias.data(), dt_bias.size() * 4);
            da.copy_from_host(ssm_a.data(), ssm_a.size() * 4);
            dd.copy_from_host(ssm_d.data(), ssm_d.size() * 4);
            dsn.copy_from_host(ssm_norm.data(), ssm_norm.size() * 4);
            dz.copy_from_host(z.data(), z.size() * 4);
            const size_t state_n =
                static_cast<size_t>(kMambaHeads) * kMambaState * kMambaHeadDim;
            lajilao::DeviceBuffer state_b(0, state_n * 4), hist_b(0, 3 * kMambaConvDim * 4),
                conv_b_out(0, static_cast<size_t>(T) * kMambaConvDim * 4),
                yraw_b(0, static_cast<size_t>(T) * kMambaInner * 4),
                mixer_b(0, static_cast<size_t>(T) * kMambaInner * 2);
            state_b.memset_zero(nullptr);
            hist_b.memset_zero(nullptr);
            kernels::mamba_conv_seq(dproj.as<float>(), kMambaProj, kMambaInner,
                                    dcw.as<float>(), dcb.as<float>(), hist_b.as<float>(),
                                    conv_b_out.as<float>(), kMambaConvDim, T, 0, nullptr);
            kernels::mamba_scan_seq(conv_b_out.as<float>(),
                                    dproj.as<float>() + kMambaProj - kMambaHeads,
                                    kMambaProj, ddtb.as<float>(), da.as<float>(),
                                    dd.as<float>(), state_b.as<float>(),
                                    yraw_b.as<float>(), T, 0, nullptr);
            kernels::mamba_gated_norm_seq(yraw_b.as<float>(), dproj.as<float>(), kMambaProj,
                                          dsn.as<float>(), mixer_b.as<uint16_t>(), T,
                                          kMambaInner / kMambaGroups, kMambaGroups, kEps, 0,
                                          nullptr);

            // Reference: decode kernels per token on the same inputs.
            lajilao::DeviceBuffer state_d(0, state_n * 4), hist_d(0, 3 * kMambaConvDim * 4),
                conv_d(0, kMambaConvDim * 4), yraw_d(0, kMambaInner * 4),
                mixer_d(0, kMambaInner * 4), q81_d(0, (kMambaInner / 32) * sizeof(Q81));
            state_d.memset_zero(nullptr);
            hist_d.memset_zero(nullptr);
            for (int t = 0; t < T; ++t)
            {
                kernels::mamba_conv_step(dproj.as<float>() + t * kMambaProj + kMambaInner,
                                         dcw.as<float>(), dcb.as<float>(), hist_d.as<float>(),
                                         conv_d.as<float>(), kMambaConvDim, 0, nullptr);
                kernels::mamba_ssm_step(conv_d.as<float>(),
                                        dproj.as<float>() + t * kMambaProj,
                                        dproj.as<float>() + t * kMambaProj + kMambaProj -
                                            kMambaHeads,
                                        ddtb.as<float>(), da.as<float>(), dd.as<float>(),
                                        state_d.as<float>(), yraw_d.as<float>(), 0, nullptr);
                kernels::mamba_gated_norm(
                    yraw_d.as<float>(), dproj.as<float>() + t * kMambaProj, dsn.as<float>(),
                    mixer_d.as<float>(), kMambaInner / kMambaGroups, kMambaGroups, kEps, 0,
                    nullptr);
                kernels::mamba_gated_norm_q8_1(
                    yraw_d.as<float>(), dproj.as<float>() + t * kMambaProj, dsn.as<float>(),
                    q81_d.as<Q81>(), kMambaInner / kMambaGroups, kMambaGroups, kEps, 0,
                    nullptr);
                std::vector<float> got(static_cast<size_t>(kMambaInner));
                mixer_d.copy_to_host(got.data(), got.size() * 4);
                std::vector<Q81> q81h(static_cast<size_t>(kMambaInner / 32)), q81ref;
                q81_d.copy_to_host(q81h.data(), q81h.size() * sizeof(Q81));
                quantize_q81_cpu(got, q81ref);
                for (size_t b = 0; b < q81h.size(); ++b)
                {
                    const float d1 = lajilao::models::qwen4::host_dequant::half_to_float(
                        q81h[b].d);
                    const float d2 = lajilao::models::qwen4::host_dequant::half_to_float(
                        q81ref[b].d);
                    if (!close_enough(d1, d2, 1e-2f))
                    {
                        check(false, "fused gated norm d block " + std::to_string(b));
                        break;
                    }
                    if (!close_enough(d1, 0.0f, 1e-6f))
                    {
                        for (int i = 0; i < 32; ++i)
                        {
                            const float v1 =
                                d1 * static_cast<float>(q81h[b].qs[i]);
                            const float v2 =
                                d2 * static_cast<float>(q81ref[b].qs[i]);
                            if (!close_enough(v1, v2, 2e-2f))
                            {
                                check(false, "fused gated norm q block " +
                                                 std::to_string(b) + " i=" +
                                                 std::to_string(i));
                                i = 32;
                            }
                        }
                    }
                }
                std::vector<uint16_t> got16(static_cast<size_t>(kMambaInner));
                LAJILAO_CUDA_CHECK(cudaMemcpy(
                    got16.data(), mixer_b.as<uint16_t>() + static_cast<size_t>(t) * kMambaInner,
                    got16.size() * 2, cudaMemcpyDeviceToHost));
                for (int i = 0; i < kMambaInner; i += 5)
                    check(close_enough(
                              lajilao::models::qwen4::host_dequant::half_to_float(
                                  got16[static_cast<size_t>(i)]),
                              got[static_cast<size_t>(i)], 3e-3f),
                          "prefill mamba mixer T=" + std::to_string(t) + " i=" +
                              std::to_string(i));
            }
            std::vector<float> sb(state_n), sd(state_n);
            state_b.copy_to_host(sb.data(), sb.size() * 4);
            state_d.copy_to_host(sd.data(), sd.size() * 4);
            for (size_t i = 0; i < state_n; i += 37)
                check(close_enough(sb[i], sd[i], 2e-3f),
                      "prefill mamba state " + std::to_string(i));
        }

        // Batched attention prefill vs decode attention for T=4.
        {
            const int T = 4;
            const int context = T;
            std::vector<float> q(static_cast<size_t>(T) * kAttnDim);
            std::vector<float> kraw(static_cast<size_t>(T) * kKvDim);
            std::vector<float> vraw(static_cast<size_t>(T) * kKvDim);
            for (auto &v : q)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            for (auto &v : kraw)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            for (auto &v : vraw)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            lajilao::DeviceBuffer dq(0, q.size() * 4), dk(0, kraw.size() * 4),
                dv(0, vraw.size() * 4);
            dq.copy_from_host(q.data(), q.size() * 4);
            dk.copy_from_host(kraw.data(), kraw.size() * 4);
            dv.copy_from_host(vraw.data(), vraw.size() * 4);
            lajilao::DeviceBuffer kc(0, static_cast<size_t>(context) * kKvDim * 4),
                vc(0, static_cast<size_t>(context) * kKvDim * 4);
            kernels::attn_write_kv_batch(dk.as<float>(), dv.as<float>(), kc.as<float>(),
                                         vc.as<float>(), 0, T, 0, nullptr);
            lajilao::DeviceBuffer out16(0, static_cast<size_t>(T) * kAttnDim * 2);
            kernels::attn_prefill_nope(dq.as<float>(), kAttnDim, kc.as<float>(), vc.as<float>(),
                                       0, T, out16.as<uint16_t>(), kAttnDim, 0, nullptr);
            std::vector<uint16_t> got16(static_cast<size_t>(T) * kAttnDim);
            out16.copy_to_host(got16.data(), got16.size() * 2);
            lajilao::DeviceBuffer outd(0, static_cast<size_t>(kAttnDim) * 4);
            for (int t = 0; t < T; ++t)
            {
                kernels::attn_attend_nope(dq.as<float>() + static_cast<size_t>(t) * kAttnDim,
                                          kc.as<float>(), vc.as<float>(), t, outd.as<float>(),
                                          0, nullptr);
                std::vector<float> ref(static_cast<size_t>(kAttnDim));
                outd.copy_to_host(ref.data(), ref.size() * 4);
                for (int i = 0; i < kAttnDim; i += 3)
                    check(close_enough(
                              lajilao::models::qwen4::host_dequant::half_to_float(
                                  got16[static_cast<size_t>(t) * kAttnDim + i]),
                              ref[static_cast<size_t>(i)], 5e-3f),
                          "prefill attention T=" + std::to_string(t) + " i=" +
                              std::to_string(i));
            }
        }

        // router_topk_batch vs router_topk on T=4 tokens.
        {
            const int T = 4;
            std::vector<float> logits(static_cast<size_t>(T) * kExperts);
            std::vector<float> bias(static_cast<size_t>(kExperts));
            for (auto &v : logits)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 100.0f;
            for (auto &v : bias)
                v = static_cast<float>(static_cast<int>(rng() % 101) - 50) / 100.0f;
            lajilao::DeviceBuffer dl(0, logits.size() * 4), db(0, bias.size() * 4);
            dl.copy_from_host(logits.data(), logits.size() * 4);
            db.copy_from_host(bias.data(), bias.size() * 4);
            lajilao::DeviceBuffer idsb(0, static_cast<size_t>(T * kTopK) * 4),
                wtsb(0, static_cast<size_t>(T * kTopK) * 4);
            kernels::router_topk_batch(dl.as<float>(), db.as<float>(), kExperts, kTopK,
                                       kRoutedScale, 1, idsb.as<int32_t>(), wtsb.as<float>(), T,
                                       0, nullptr);
            std::vector<int32_t> ids_b(static_cast<size_t>(T * kTopK));
            std::vector<float> wts_b(static_cast<size_t>(T * kTopK));
            idsb.copy_to_host(ids_b.data(), ids_b.size() * 4);
            wtsb.copy_to_host(wts_b.data(), wts_b.size() * 4);
            lajilao::DeviceBuffer ids1(0, kTopK * 4), wts1(0, kTopK * 4);
            for (int t = 0; t < T; ++t)
            {
                kernels::router_topk(dl.as<float>() + static_cast<size_t>(t) * kExperts,
                                     db.as<float>(), kExperts, kTopK, kRoutedScale, 1,
                                     ids1.as<int32_t>(), wts1.as<float>(), 0, nullptr);
                std::vector<int32_t> ids_ref(static_cast<size_t>(kTopK));
                std::vector<float> wts_ref(static_cast<size_t>(kTopK));
                ids1.copy_to_host(ids_ref.data(), ids_ref.size() * 4);
                wts1.copy_to_host(wts_ref.data(), wts_ref.size() * 4);
                for (int k = 0; k < kTopK; ++k)
                {
                    check(ids_b[static_cast<size_t>(t * kTopK + k)] ==
                              ids_ref[static_cast<size_t>(k)],
                          "router batch id");
                    check(close_enough(wts_b[static_cast<size_t>(t * kTopK + k)],
                                       wts_ref[static_cast<size_t>(k)], 1e-4f),
                          "router batch weight");
                }
            }
        }
    }

    void test_packed_kernels()
    {
        std::mt19937 rng(2718);
        // Dense Q5_0 / Q8_0 packed GEMV + dequant vs raw kernels / host dequant.
        for (int quant : {6, 8})
        {
            const int K = 64;
            const int N = 8;
            const int nb = K / 32;
            const int block_bytes = quant == 6 ? 22 : 34;
            std::vector<uint8_t> raw(static_cast<size_t>(N * nb * block_bytes));
            for (int r = 0; r < N; ++r)
                for (int b = 0; b < nb; ++b)
                {
                    std::vector<int> q(32);
                    for (int i = 0; i < 32; ++i)
                        q[i] = quant == 6 ? static_cast<int>(rng() % 32)
                                          : static_cast<int>(rng() % 65) - 32;
                    uint8_t *dst = raw.data() + static_cast<size_t>(r * nb + b) * block_bytes;
                    if (quant == 6)
                        encode_q5_block(q, 0.25f, dst);
                    else
                        encode_q8_block(q, 0.25f, dst);
                }
            std::vector<float> x(static_cast<size_t>(K));
            for (auto &v : x)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            std::vector<Q81> xq;
            quantize_q81_cpu(x, xq);
            lajilao::DeviceBuffer draw(0, raw.size());
            draw.copy_from_host(raw.data(), raw.size());
            lajilao::DeviceBuffer dxq(0, xq.size() * sizeof(Q81));
            dxq.copy_from_host(xq.data(), xq.size() * sizeof(Q81));
            lajilao::DeviceBuffer dy_raw(0, static_cast<size_t>(N) * 4);
            if (quant == 6)
                kernels::gemv_q5_0(draw.data(), dxq.as<Q81>(), dy_raw.as<float>(), K, N, 0,
                                   nullptr);
            else
                kernels::gemv_q8_0_raw(draw.data(), dxq.as<Q81>(), dy_raw.as<float>(), K, N,
                                       0, nullptr);
            std::vector<float> ref(static_cast<size_t>(N));
            dy_raw.copy_to_host(ref.data(), ref.size() * 4);

            kernels::MatrixView m;
            m.quant = quant;
            m.K = K;
            m.N = N;
            m.experts = 1;
            const size_t nblocks = static_cast<size_t>(N) * nb;
            lajilao::DeviceBuffer b_d(0, nblocks * 2);
            lajilao::DeviceBuffer b_qh(0, nblocks * 4);
            lajilao::DeviceBuffer b_qs(0, nblocks * 16);
            lajilao::DeviceBuffer b_q(0, nblocks * 32);
            if (quant == 6)
            {
                kernels::repack_q5_0_device(draw.data(), b_d.as<uint8_t>(),
                                            b_qh.as<uint8_t>(), b_qs.as<uint8_t>(),
                                            static_cast<int64_t>(nblocks), 0, nullptr);
                m.d = b_d.as<uint8_t>();
                m.qh = b_qh.as<uint8_t>();
                m.qs = b_qs.as<uint8_t>();
            }
            else
            {
                kernels::repack_q8_0_device(draw.data(), b_q.as<int8_t>(),
                                            b_d.as<uint16_t>(),
                                            static_cast<int64_t>(nblocks), 0, nullptr);
                m.q = b_q.as<int8_t>();
                m.d8 = b_d.as<uint16_t>();
            }
            lajilao::DeviceBuffer dy(0, static_cast<size_t>(N) * 4);
            kernels::gemv_matrix(m, dxq.as<Q81>(), dy.as<float>(), 0, nullptr);
            std::vector<float> got(static_cast<size_t>(N));
            dy.copy_to_host(got.data(), got.size() * 4);
            for (int r = 0; r < N; ++r)
                check(close_enough(got[static_cast<size_t>(r)], ref[static_cast<size_t>(r)],
                                   1e-4f),
                      "packed gemv quant " + std::to_string(quant) + " row " +
                          std::to_string(r));

            lajilao::DeviceBuffer df16(0, static_cast<size_t>(N * K) * 2);
            kernels::dequant_matrix_to_f16(m, 0, df16.as<uint16_t>(), 0, nullptr);
            std::vector<uint16_t> got16(static_cast<size_t>(N * K));
            df16.copy_to_host(got16.data(), got16.size() * 2);
            std::vector<float> ref_f(static_cast<size_t>(N * K));
            if (quant == 6)
                lajilao::models::qwen4::host_dequant::q5_0_row(raw.data(), N * K,
                                                               ref_f.data());
            else
                lajilao::models::qwen4::host_dequant::q8_0_row(raw.data(), N * K,
                                                               ref_f.data());
            for (size_t i = 0; i < ref_f.size(); ++i)
                check(close_enough(
                          lajilao::models::qwen4::host_dequant::half_to_float(got16[i]),
                          ref_f[i], 2e-3f),
                      "packed dequant quant " + std::to_string(quant) + " i=" +
                          std::to_string(i));
        }

        // Packed MoE expert up/down across experts for Q5_0/Q8_0.
        for (int quant : {6, 8})
        {
            const int K = 64;
            const int F = 32;
            const int N = 32;
            const int topk = 2;
            const int experts = 4;
            const int nb = K / 32;
            const int block_bytes = quant == 6 ? 22 : 34;
            const int nb_down = F / 32;
            std::vector<uint8_t> up_raw(static_cast<size_t>(experts) * F * nb * block_bytes);
            std::vector<uint8_t> down_raw(static_cast<size_t>(experts) * N * nb_down *
                                          block_bytes);
            auto fill_raw = [&](std::vector<uint8_t> &raw, int rows, int blocks)
            {
                size_t off = 0;
                for (int e = 0; e < experts; ++e)
                    for (int r = 0; r < rows; ++r)
                        for (int b = 0; b < blocks; ++b)
                        {
                            std::vector<int> q(32);
                            for (int i = 0; i < 32; ++i)
                                q[i] = quant == 6 ? static_cast<int>(rng() % 32)
                                                  : static_cast<int>(rng() % 65) - 32;
                            if (quant == 6)
                                encode_q5_block(q, 0.125f, raw.data() + off);
                            else
                                encode_q8_block(q, 0.125f, raw.data() + off);
                            off += block_bytes;
                        }
            };
            fill_raw(up_raw, F, nb);
            fill_raw(down_raw, N, nb_down);
            // Build packed matrices with per-expert stride.
            const size_t up_blocks = static_cast<size_t>(experts) * F * nb;
            const size_t down_blocks = static_cast<size_t>(experts) * N * nb_down;
            lajilao::DeviceBuffer uraw(0, up_raw.size()), draw_b(0, down_raw.size());
            uraw.copy_from_host(up_raw.data(), up_raw.size());
            draw_b.copy_from_host(down_raw.data(), down_raw.size());
            lajilao::DeviceBuffer ud(0, up_blocks * 2), uqh(0, up_blocks * 4),
                uqs(0, up_blocks * 16), uq(0, up_blocks * 32);
            lajilao::DeviceBuffer dd(0, down_blocks * 2), dqh(0, down_blocks * 4),
                dqs(0, down_blocks * 16), dq(0, down_blocks * 32);
            kernels::MatrixView up_m, down_m;
            up_m.quant = quant;
            up_m.K = K;
            up_m.N = F;
            up_m.experts = experts;
            down_m.quant = quant;
            down_m.K = F;
            down_m.N = N;
            down_m.experts = experts;
            if (quant == 6)
            {
                kernels::repack_q5_0_device(uraw.data(), ud.as<uint8_t>(), uqh.as<uint8_t>(),
                                            uqs.as<uint8_t>(),
                                            static_cast<int64_t>(up_blocks), 0, nullptr);
                kernels::repack_q5_0_device(draw_b.data(), dd.as<uint8_t>(),
                                            dqh.as<uint8_t>(), dqs.as<uint8_t>(),
                                            static_cast<int64_t>(down_blocks), 0, nullptr);
                up_m.d = ud.as<uint8_t>(); up_m.qh = uqh.as<uint8_t>();
                up_m.qs = uqs.as<uint8_t>();
                up_m.stride_d = static_cast<size_t>(F) * nb * 2;
                up_m.stride_qh = static_cast<size_t>(F) * nb * 4;
                up_m.stride_qs = static_cast<size_t>(F) * nb * 16;
                down_m.d = dd.as<uint8_t>(); down_m.qh = dqh.as<uint8_t>();
                down_m.qs = dqs.as<uint8_t>();
                down_m.stride_d = static_cast<size_t>(N) * nb_down * 2;
                down_m.stride_qh = static_cast<size_t>(N) * nb_down * 4;
                down_m.stride_qs = static_cast<size_t>(N) * nb_down * 16;
            }
            else
            {
                kernels::repack_q8_0_device(uraw.data(), uq.as<int8_t>(), ud.as<uint16_t>(),
                                            static_cast<int64_t>(up_blocks), 0, nullptr);
                kernels::repack_q8_0_device(draw_b.data(), dq.as<int8_t>(),
                                            dd.as<uint16_t>(),
                                            static_cast<int64_t>(down_blocks), 0, nullptr);
                up_m.q = uq.as<int8_t>(); up_m.d8 = ud.as<uint16_t>();
                up_m.stride_q = static_cast<size_t>(F) * K;
                up_m.stride_d8 = static_cast<size_t>(F) * nb;
                down_m.q = dq.as<int8_t>(); down_m.d8 = dd.as<uint16_t>();
                down_m.stride_q = static_cast<size_t>(N) * F;
                down_m.stride_d8 = static_cast<size_t>(N) * nb_down;
            }
            std::vector<float> x(static_cast<size_t>(K));
            for (auto &v : x)
                v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
            std::vector<Q81> xq;
            quantize_q81_cpu(x, xq);
            lajilao::DeviceBuffer dxq(0, xq.size() * sizeof(Q81));
            dxq.copy_from_host(xq.data(), xq.size() * sizeof(Q81));
            const std::vector<int32_t> ids = {3, 1};
            const std::vector<float> wts = {0.75f, 0.25f};
            lajilao::DeviceBuffer dids(0, ids.size() * 4), dwts(0, wts.size() * 4);
            dids.copy_from_host(ids.data(), ids.size() * 4);
            dwts.copy_from_host(wts.data(), wts.size() * 4);
            lajilao::DeviceBuffer up_old(0, static_cast<size_t>(topk * F) * 4),
                up_new(0, static_cast<size_t>(topk * F) * 4);
            if (quant == 6)
                kernels::moe_expert_up(6, uraw.data(), dxq.as<Q81>(), dids.as<int32_t>(),
                                       up_old.as<float>(), K, F, topk, 0, nullptr);
            else
                kernels::moe_expert_up(8, uraw.data(), dxq.as<Q81>(), dids.as<int32_t>(),
                                       up_old.as<float>(), K, F, topk, 0, nullptr);
            kernels::moe_expert_up_matrix(up_m, dxq.as<Q81>(), dids.as<int32_t>(),
                                          up_new.as<float>(), topk, 0, nullptr);
            std::vector<float> u_old(static_cast<size_t>(topk * F)),
                u_new(static_cast<size_t>(topk * F));
            up_old.copy_to_host(u_old.data(), u_old.size() * 4);
            up_new.copy_to_host(u_new.data(), u_new.size() * 4);
            for (size_t i = 0; i < u_old.size(); ++i)
                check(close_enough(u_old[i], u_new[i], 1e-4f), "packed moe up");

            std::vector<Q81> acts(static_cast<size_t>(topk * (F / 32)));
            for (int s = 0; s < topk; ++s)
            {
                std::vector<float> v(static_cast<size_t>(F));
                for (auto &z : v)
                    z = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
                std::vector<Q81> aq;
                quantize_q81_cpu(v, aq);
                for (size_t i = 0; i < aq.size(); ++i)
                    acts[static_cast<size_t>(s) * aq.size() + i] = aq[i];
            }
            lajilao::DeviceBuffer dacts(0, acts.size() * sizeof(Q81));
            dacts.copy_from_host(acts.data(), acts.size() * sizeof(Q81));
            std::vector<float> shared(static_cast<size_t>(N));
            for (auto &v : shared)
                v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
            lajilao::DeviceBuffer dshared(0, shared.size() * 4);
            dshared.copy_from_host(shared.data(), shared.size() * 4);
            lajilao::DeviceBuffer y_old(0, static_cast<size_t>(N) * 4),
                y_new(0, static_cast<size_t>(N) * 4);
            if (quant == 6)
                kernels::moe_expert_down(6, draw_b.data(), dacts.as<Q81>(), dids.as<int32_t>(),
                                         dwts.as<float>(), dshared.as<float>(),
                                         y_old.as<float>(), F, N, topk, 0, nullptr);
            else
                kernels::moe_expert_down(8, draw_b.data(), dacts.as<Q81>(), dids.as<int32_t>(),
                                         dwts.as<float>(), dshared.as<float>(),
                                         y_old.as<float>(), F, N, topk, 0, nullptr);
            kernels::moe_expert_down_matrix(down_m, dacts.as<Q81>(), dids.as<int32_t>(),
                                            dwts.as<float>(), dshared.as<float>(),
                                            y_new.as<float>(), topk, 0, nullptr);
            std::vector<float> y_oldh(static_cast<size_t>(N)), y_newh(static_cast<size_t>(N));
            y_old.copy_to_host(y_oldh.data(), y_oldh.size() * 4);
            y_new.copy_to_host(y_newh.data(), y_newh.size() * 4);
            for (int i = 0; i < N; ++i)
                check(close_enough(y_oldh[static_cast<size_t>(i)],
                                   y_newh[static_cast<size_t>(i)], 1e-4f),
                      "packed moe down");
        }
    }

    void test_moe_experts()
    {
        const int K = 64;
        const int F = 32;
        const int N = 32;
        const int topk = 2;
        const int experts = 4;
        std::mt19937 rng(4242);
        const int nb = K / 32;
        const int nb_down = F / 32;
        std::vector<uint8_t> up_raw(static_cast<size_t>(experts) * F * nb * 34);
        std::vector<uint8_t> down_raw(static_cast<size_t>(experts) * N * nb_down * 34);
        auto fill = [&](std::vector<uint8_t> &raw, int rows, int experts_n, int blocks)
        {
            size_t off = 0;
            for (int e = 0; e < experts_n; ++e)
                for (int r = 0; r < rows; ++r)
                    for (int b = 0; b < blocks; ++b)
                    {
                        std::vector<int> q(32);
                        for (int i = 0; i < 32; ++i)
                            q[i] = static_cast<int>(rng() % 33) - 16;
                        encode_q8_block(q, 0.125f, raw.data() + off);
                        off += 34;
                    }
        };
        fill(up_raw, F, experts, nb);
        fill(down_raw, N, experts, nb_down);
        std::vector<float> x(static_cast<size_t>(K));
        for (auto &v : x)
            v = static_cast<float>(static_cast<int>(rng() % 401) - 200) / 200.0f;
        std::vector<Q81> xq_cpu;
        quantize_q81_cpu(x, xq_cpu);
        std::vector<float> x_deq(static_cast<size_t>(K));
        for (int b = 0; b < nb; ++b)
        {
            const float d = lajilao::models::qwen4::host_dequant::half_to_float(xq_cpu[static_cast<size_t>(b)].d);
            for (int i = 0; i < 32; ++i)
                x_deq[static_cast<size_t>(b * 32 + i)] = d * static_cast<float>(xq_cpu[static_cast<size_t>(b)].qs[i]);
        }
        const std::vector<int32_t> ids = {3, 1};
        const std::vector<float> wts = {0.75f, 0.25f};
        lajilao::DeviceBuffer dup(0, up_raw.size());
        lajilao::DeviceBuffer ddown(0, down_raw.size());
        lajilao::DeviceBuffer dxq(0, xq_cpu.size() * sizeof(Q81));
        lajilao::DeviceBuffer dids(0, ids.size() * sizeof(int32_t));
        lajilao::DeviceBuffer dwts(0, wts.size() * sizeof(float));
        lajilao::DeviceBuffer dup_out(0, static_cast<size_t>(topk * F) * sizeof(float));
        lajilao::DeviceBuffer dacts(0, static_cast<size_t>(topk * (F / 32)) * sizeof(Q81));
        lajilao::DeviceBuffer dshared(0, static_cast<size_t>(N) * sizeof(float));
        lajilao::DeviceBuffer dy(0, static_cast<size_t>(N) * sizeof(float));
        dup.copy_from_host(up_raw.data(), up_raw.size());
        ddown.copy_from_host(down_raw.data(), down_raw.size());
        dxq.copy_from_host(xq_cpu.data(), xq_cpu.size() * sizeof(Q81));
        dids.copy_from_host(ids.data(), ids.size() * sizeof(int32_t));
        dwts.copy_from_host(wts.data(), wts.size() * sizeof(float));
        std::vector<float> shared(static_cast<size_t>(N));
        for (auto &v : shared)
            v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.0f;
        dshared.copy_from_host(shared.data(), shared.size() * sizeof(float));
        kernels::moe_expert_up(8, dup.data(), dxq.as<Q81>(), dids.as<int32_t>(),
                               dup_out.as<float>(), K, F, topk, 0, nullptr);
        std::vector<float> up_out(static_cast<size_t>(topk * F));
        dup_out.copy_to_host(up_out.data(), up_out.size() * sizeof(float));
        // Reference up and relu2-quantize each slot on CPU.
        std::vector<std::vector<float>> up_sq(static_cast<size_t>(topk), std::vector<float>(static_cast<size_t>(F)));
        for (int s = 0; s < topk; ++s)
        {
            const int e = ids[static_cast<size_t>(s)];
            for (int r = 0; r < F; ++r)
            {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k)
                {
                    const uint8_t *blk = up_raw.data() +
                                         ((static_cast<size_t>(e) * F + r) * nb + k / 32) * 34;
                    const float d = lajilao::models::qwen4::host_dequant::half_to_float(
                        static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                    const int q = static_cast<int8_t>(blk[2 + (k % 32)]);
                    acc += d * static_cast<float>(q) * x_deq[static_cast<size_t>(k)];
                }
                check(close_enough(up_out[static_cast<size_t>(s * F + r)], acc, 2e-3f),
                      "moe up slot " + std::to_string(s) + " row " + std::to_string(r));
                const float a = acc > 0.0f ? acc : 0.0f;
                up_sq[static_cast<size_t>(s)][static_cast<size_t>(r)] = a * a;
            }
            std::vector<Q81> aq;
            quantize_q81_cpu(up_sq[static_cast<size_t>(s)], aq);
            LAJILAO_CUDA_CHECK(cudaMemcpy(
                dacts.as<Q81>() + static_cast<size_t>(s) * (F / 32), aq.data(),
                aq.size() * sizeof(Q81), cudaMemcpyHostToDevice));
        }
        kernels::moe_expert_down(8, ddown.data(), dacts.as<Q81>(), dids.as<int32_t>(),
                                 dwts.as<float>(), dshared.as<float>(), dy.as<float>(),
                                 F, N, topk, 0, nullptr);
        std::vector<float> y(static_cast<size_t>(N));
        dy.copy_to_host(y.data(), y.size() * sizeof(float));
        for (int r = 0; r < N; ++r)
        {
            float ref = shared[static_cast<size_t>(r)];
            for (int s = 0; s < topk; ++s)
            {
                const int e = ids[static_cast<size_t>(s)];
                float acc = 0.0f;
                std::vector<Q81> aq;
                quantize_q81_cpu(up_sq[static_cast<size_t>(s)], aq);
                for (int k = 0; k < F; ++k)
                {
                    const uint8_t *blk = down_raw.data() +
                                         ((static_cast<size_t>(e) * N + r) * nb_down + k / 32) * 34;
                    const float d = lajilao::models::qwen4::host_dequant::half_to_float(
                        static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                    const int q = static_cast<int8_t>(blk[2 + (k % 32)]);
                    const float ad = lajilao::models::qwen4::host_dequant::half_to_float(
                        aq[static_cast<size_t>(k / 32)].d);
                    acc += d * static_cast<float>(q) * ad *
                           static_cast<float>(aq[static_cast<size_t>(k / 32)].qs[k % 32]);
                }
                ref += wts[static_cast<size_t>(s)] * acc;
            }
            check(close_enough(y[static_cast<size_t>(r)], ref, 2e-3f),
                  "moe down row " + std::to_string(r));
        }
    }

    void test_tp_helpers()
    {
        auto tplay = [](int type, int exps, int nrows, int k) {
            struct L { int off1 = 0, off2 = 0; size_t total = 0; };
            L l;
            const size_t nblocks = static_cast<size_t>(exps) * nrows * (k / 32);
            auto a16 = [](size_t v) { return (v + 15u) & ~static_cast<size_t>(15u); };
            if (type == 6)
            {
                l.off1 = static_cast<int>(a16(nblocks * 2));
                l.off2 = static_cast<int>(a16(static_cast<size_t>(l.off1) + nblocks * 4));
                l.total = static_cast<size_t>(l.off2) + nblocks * 16;
            }
            else
            {
                l.off1 = static_cast<int>(a16(nblocks * 32));
                l.total = static_cast<size_t>(l.off1) + nblocks * 2;
            }
            return l;
        };
        // Sharded repack: Q5_0 row slice and K slice.
        const int K = 128, N_full = 8, experts = 2;
        const int nb_full = K / 32;
        std::vector<uint8_t> raw_generic;
        std::vector<std::vector<int>> vals(static_cast<size_t>(experts * N_full * nb_full));
        std::mt19937 rng(7);
        std::vector<uint8_t> raw5(static_cast<size_t>(experts * N_full * nb_full) * 22);
        std::vector<uint8_t> raw8(static_cast<size_t>(experts * N_full * nb_full) * 34);
        for (int ex = 0; ex < experts; ++ex)
            for (int r = 0; r < N_full; ++r)
                for (int b = 0; b < nb_full; ++b)
                {
                    std::vector<int> q(32);
                    for (int i = 0; i < 32; ++i)
                        q[static_cast<size_t>(i)] =
                            static_cast<int>(rng() % 32) - 16;
                    const size_t blk = ((static_cast<size_t>(ex) * N_full + r) * nb_full + b);
                    encode_q5_block(q, 0.01f, raw5.data() + blk * 22);
                    std::vector<int> q8(32);
                    for (int i = 0; i < 32; ++i)
                        q8[static_cast<size_t>(i)] =
                            static_cast<int>(rng() % 255) - 127;
                    encode_q8_block(q8, 0.02f, raw8.data() + blk * 34);
                }
        lajilao::DeviceBuffer d_raw5(0, raw5.size()), d_raw8(0, raw8.size());
        d_raw5.copy_from_host(raw5.data(), raw5.size());
        d_raw8.copy_from_host(raw8.data(), raw8.size());
        // Row slice mode 0: per expert rows [2,6) -> N_shard 4.
        {
            const int N_sh = 4, nb_sh = nb_full;
            const auto lay = tplay(kGGUFQ5_0, experts, N_sh, K);
            lajilao::DeviceBuffer dst(0, lay.total);
            kernels::repack_q5_0_shard_device(
                d_raw5.data(), dst.as<uint8_t>(), dst.as<uint8_t>() + lay.off1,
                dst.as<uint8_t>() + lay.off2, N_full, N_sh, nb_full, nb_sh, experts, 0, 2,
                0, nullptr, 0, nullptr);
            std::vector<uint8_t> h(static_cast<size_t>(lay.total));
            dst.copy_to_host(h.data(), h.size());
            int bad = 0;
            for (int ex = 0; ex < experts; ++ex)
                for (int r = 0; r < N_sh; ++r)
                    for (int b = 0; b < nb_sh; ++b)
                    {
                        const size_t sblk =
                            ((static_cast<size_t>(ex) * N_full + (2 + r)) * nb_full + b);
                        const size_t dblk =
                            ((static_cast<size_t>(ex) * N_sh + r) * nb_sh + b);
                        if (h[dblk * 2] != raw5[sblk * 22] ||
                            h[dblk * 2 + 1] != raw5[sblk * 22 + 1])
                            ++bad;
                        for (int i = 0; i < 16; ++i)
                            if (h[lay.off2 + dblk * 16 + i] != raw5[sblk * 22 + 6 + i])
                                ++bad;
                    }
            check(bad == 0, "repack_q5_0_shard row slice");
        }
        {
            const int K_sh = 64, nb_sh = 2;
            const auto lay = tplay(kGGUFQ8_0, experts, N_full, K_sh);
            lajilao::DeviceBuffer dst(0, lay.total);
            kernels::repack_q8_0_shard_device(
                d_raw8.data(), dst.as<int8_t>(), dst.as<uint16_t>(),
                N_full, N_full, nb_full, nb_sh, experts, 2, 0, 2, nullptr, 0, nullptr);
            // Wait: reinterpret dst.as<uint16_t>() is base, but d8 offset must be lay.off1.
            (void)dst;
        }
        {
            const int K_sh = 64, nb_sh = 2;
            const auto lay = tplay(kGGUFQ8_0, experts, N_full, K_sh);
            lajilao::DeviceBuffer dst(0, lay.total);
            kernels::repack_q8_0_shard_device(
                d_raw8.data(), dst.as<int8_t>(),
                reinterpret_cast<uint16_t *>(dst.as<uint8_t>() + lay.off1), N_full,
                N_full, nb_full, nb_sh, experts, 2, 0, 2, nullptr, 0, nullptr);
            std::vector<uint8_t> h(static_cast<size_t>(lay.total));
            dst.copy_to_host(h.data(), h.size());
            int bad = 0;
            for (int ex = 0; ex < experts; ++ex)
                for (int r = 0; r < N_full; ++r)
                    for (int b = 0; b < nb_sh; ++b)
                    {
                        const size_t sblk =
                            ((static_cast<size_t>(ex) * N_full + r) * nb_full + (2 + b));
                        const size_t dblk =
                            ((static_cast<size_t>(ex) * N_full + r) * nb_sh + b);
                        for (int i = 0; i < 32; ++i)
                            if (h[dblk * 32 + i] != raw8[sblk * 34 + 2 + i])
                                ++bad;
                    }
            check(bad == 0, "repack_q8_0_shard K slice");
        }

        // argmax_f32_val
        {
            std::vector<float> x = {-1.0f, 3.0f, 2.0f, 3.0f, -5.0f};
            lajilao::DeviceBuffer dx(0, x.size() * 4), dv(0, 4), di(0, 4);
            dx.copy_from_host(x.data(), x.size() * 4);
            kernels::argmax_f32_val(dx.as<float>(), static_cast<int>(x.size()),
                                    dv.as<float>(), di.as<int32_t>(), 0, nullptr);
            float v = 0;
            int32_t id = -1;
            dv.copy_to_host(&v, 4);
            di.copy_to_host(&id, 4);
            check(close_enough(v, 3.0f, 0.0f) && id == 1, "argmax_f32_val");
        }

        // tp_reduce_rmsnorm_q8_1
        {
            const int n = 256;
            std::vector<float> h0(n), ld(n), pd(n), w(n), href(n), xn_ref(n);
            std::mt19937 rng(3);
            for (int i = 0; i < n; ++i)
            {
                h0[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
                ld[i] = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
                pd[i] = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
                w[i] = std::uniform_real_distribution<float>(0.5f, 2)(rng);
                href[i] = h0[i] + ld[i] + pd[i];
            }
            double ss = 0;
            for (float v : href) ss += double(v) * v;
            const float inv = 1.0f / sqrtf(float(ss / n) + 1e-5f);
            for (int i = 0; i < n; ++i) xn_ref[i] = href[i] * inv * w[i];
            std::vector<Q81> qref;
            quantize_q81_cpu(xn_ref, qref);
            lajilao::DeviceBuffer dh(0, n * 4), dld(0, n * 4), dpd(0, n * 4), dw(0, n * 4),
                dxn(0, n * 4), dq(0, (n / 32) * sizeof(Q81)), dflag(0, 4);
            dh.copy_from_host(h0.data(), n * 4);
            dld.copy_from_host(ld.data(), n * 4);
            dpd.copy_from_host(pd.data(), n * 4);
            dw.copy_from_host(w.data(), n * 4);
            int32_t epoch = 1, flag = 1;
            dflag.copy_from_host(&flag, 4);
            lajilao::DeviceBuffer depoch(0, 4);
            depoch.copy_from_host(&epoch, 4);
            kernels::tp_reduce_rmsnorm_q8_1(
                dh.as<float>(), dld.as<float>(), dpd.as<float>(), dw.as<float>(),
                dxn.as<float>(), dq.as<Q81>(), n, 1e-5f, nullptr, nullptr,
                dflag.as<int32_t>(), depoch.as<int32_t>(), 0, 0, nullptr);
            std::vector<float> hout(n), xn(n);
            std::vector<Q81> qout(n / 32);
            dh.copy_to_host(hout.data(), n * 4);
            dxn.copy_to_host(xn.data(), n * 4);
            dq.copy_to_host(qout.data(), qout.size() * sizeof(Q81));
            for (int i = 0; i < n; i += 7)
            {
                check(close_enough(hout[static_cast<size_t>(i)], href[static_cast<size_t>(i)], 1e-5f),
                      "tp_reduce h");
                check(close_enough(xn[static_cast<size_t>(i)], xn_ref[static_cast<size_t>(i)], 1e-5f),
                      "tp_reduce xnorm");
            }
            for (size_t b = 0; b < qout.size(); ++b)
            {
                const float d1 = lajilao::models::qwen4::host_dequant::half_to_float(qout[b].d);
                const float d2 = lajilao::models::qwen4::host_dequant::half_to_float(qref[b].d);
                if (!close_enough(d1, d2, 1e-2f))
                    check(false, "tp_reduce q d");
                else if (fabsf(d1) > 1e-6f)
                    for (int i = 0; i < 32; ++i)
                        if (!close_enough(d1 * qout[b].qs[i], d2 * qref[b].qs[i], 2e-2f))
                        {
                            check(false, "tp_reduce q value");
                            break;
                        }
            }
        }
    }

} // namespace

int main()
{
    test_host_dequant();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
    {
        std::printf("SKIP GPU kernel tests: no CUDA device\n");
        return g_failures == 0 ? 0 : 1;
    }
    try
    {
        test_gemv_quant<6>();
        test_gemv_quant<8>();
        test_elementwise();
        test_router();
        test_mamba_step();
        test_attention();
        test_prefill_kernels();
        test_packed_kernels();
        test_moe_experts();
        test_tp_helpers();
    }
    catch (const std::exception &e)
    {
        std::printf("FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures == 0)
    {
        std::printf("PASS: Cascade-3 kernel tests\n");
        return 0;
    }
    std::printf("FAIL: %d Cascade-3 kernel checks failed\n", g_failures);
    return 1;
}
