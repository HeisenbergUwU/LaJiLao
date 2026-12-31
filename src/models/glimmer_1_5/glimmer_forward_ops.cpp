// Glimmer 1.5 forward stage launches. Shared by PP decode, TP decode,
// batched prefill and TP batched prefill; kernel order matches the original.
#include "lajilao/models/glimmer_1_5/glimmer_forward_ops.hpp"

#include <cmath>
namespace q4k_dp4a = ::lajilao::models::glimmer_1_5::kernels::q4k_dp4a;
namespace q6k = ::lajilao::models::glimmer_1_5::kernels::q6k;

namespace lajilao::models::glimmer_1_5::forward_ops
{
    namespace
    {
        uint8_t *q8_bytes(DeviceBuffer &buf)
        {
            return static_cast<uint8_t *>(buf.data());
        }

        fused_ops::block_q8_1 *q8_blocks(DeviceBuffer &buf)
        {
            return static_cast<fused_ops::block_q8_1 *>(buf.data());
        }

        void batch_prepack_if_needed(DeviceContext &c, int K, int T, bool reuse_packed)
        {
            if (!reuse_packed)
                return;
            tc_gemm::prepack_q8_1_mmq(q8_blocks(c.batch.q8_buf), c.batch.q8_packed.data(), K, T,
                                      c.device, c.stream->get());
        }

        void batch_project_act(DeviceContext &c, const GpuMatrix &w, int T, float *y,
                               bool reuse_packed)
        {
            if (reuse_packed)
            {
                tc_gemm::gemm_q4k_q8_1_packed(w.buf.data(), c.batch.q8_packed.data(), y, w.k,
                                              w.n, T, c.device, c.stream->get());
                return;
            }
            project_q8_batch(c, w, q8_bytes(c.batch.q8_buf), y, T);
        }

        float attention_scale(int head_dim)
        {
            return 1.0f / std::sqrt(static_cast<float>(head_dim));
        }
    } // namespace

    void project_q8(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y)
    {
        q4k_dp4a::gemv_q4k_q8_1(w.buf.data(), x_q8, y, w.k, w.n, 1, c.device,
                                c.stream->get());
    }

    void project_q8_multi(DeviceContext &c, const void *x_q8, const GpuMatrix *const *w,
                          float *const *y, int nseg)
    {
        q4k_dp4a::GemvT1Segment segs[4];
        for (int i = 0; i < nseg; ++i)
        {
            segs[i].weights = w[i]->buf.data();
            segs[i].y = y[i];
            segs[i].K = w[i]->k;
            segs[i].N = w[i]->n;
        }
        q4k_dp4a::gemv_q4k_q8_1_multi_t1(segs, nseg, x_q8, c.device, c.stream->get());
    }

    void project_q8_batch(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y, int T)
    {
        tc_gemm::gemm_q4k_q8_1(w.buf.data(), x_q8, y, w.k, w.n, T, c.device, c.stream->get());
    }

    void project_q8_batch_multi(DeviceContext &c, int T, const void *x_q8,
                                const GpuMatrix *const *w, float *const *y, int nseg)
    {
        tc_gemm::GemmQ4KSegment segs[4];
        for (int i = 0; i < nseg; ++i)
        {
            segs[i].weights = w[i]->buf.data();
            segs[i].y = y[i];
            segs[i].K = w[i]->k;
            segs[i].N = w[i]->n;
        }
        tc_gemm::gemm_q4k_q8_1_multi(segs, nseg, x_q8, T, c.device, c.stream->get());
    }

    void decode_attention_qkv(DeviceContext &c, LayerWeights &lw,
                              const GlimmerConfig &cfg, int pos, bool dyn, bool sliding,
                              int ring_cap, bool kv_int8, int n_head, int n_kv)
    {
        cudaStream_t stream = c.stream->get();
        auto *q8 = q8_blocks(c.q8_buf);
        const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
        float *ys[4] = {c.q.as<float>(), c.k.as<float>(), c.v.as<float>(), c.gate.as<float>()};
        project_q8_multi(c, q8, ws, ys, 4);

        if (dyn)
        {
            if (kv_int8)
                glimmer_kernels::qk_norm_rope_kv_int8_dyn(
                    c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                    lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                    lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                    c.pos_dev.as<int32_t>(), n_head, n_kv, cfg.head_dim, cfg.rms_eps,
                    cfg.rope_base, sliding, stream, ring_cap);
            else
                glimmer_kernels::qk_norm_rope_kv_dyn(
                    c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                    lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(), lw.cache_k.data(),
                    lw.cache_v.data(), c.pos_dev.as<int32_t>(), n_head, n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, sliding, stream, ring_cap);
        }
        else
        {
            if (kv_int8)
                batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                    c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                    lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                    lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), pos, 1, n_head,
                    n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, sliding, c.device, stream,
                    ring_cap);
            else
                batch_ops::qk_norm_rope_kv_batch_on_device(
                    c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                    lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(), lw.cache_k.data(),
                    lw.cache_v.data(), pos, 1, n_head, n_kv, cfg.head_dim, cfg.rms_eps,
                    cfg.rope_base, sliding, c.device, stream, ring_cap);
        }

        const float scale = attention_scale(cfg.head_dim);
        if (dyn)
        {
            if (kv_int8)
                glimmer_kernels::gqa_attention_int8_dyn(
                    c.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                    c.attn_out.as<float>(), c.pos_dev.as<int32_t>(), n_head, n_kv,
                    cfg.head_dim, sliding ? cfg.sliding_window : 0, scale, stream, ring_cap);
            else
                glimmer_kernels::gqa_attention_dyn(
                    c.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                    c.attn_out.as<float>(), c.pos_dev.as<int32_t>(), n_head, n_kv,
                    cfg.head_dim, sliding ? cfg.sliding_window : 0, scale, stream, ring_cap);
        }
        else
        {
            if (kv_int8)
                batch_ops::gqa_attention_batch_int8_on_device(
                    c.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                    c.attn_out.as<float>(), pos, 1, n_head, n_kv, cfg.head_dim,
                    sliding ? cfg.sliding_window : 0, scale, c.device, stream,
                    c.batch.attn_split.as<float>(), ring_cap);
            else
                batch_ops::gqa_attention_batch_on_device(
                    c.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                    c.attn_out.as<float>(), pos, 1, n_head, n_kv, cfg.head_dim,
                    sliding ? cfg.sliding_window : 0, scale, c.device, stream,
                    c.batch.attn_split.as<float>(), ring_cap);
        }
    }

    void decode_attention_out(DeviceContext &c, LayerWeights &lw, int q_dim_local,
                              float *dest)
    {
        auto *q8 = q8_blocks(c.q8_buf);
        fused_ops::attn_gate_q8_1(c.attn_out.as<float>(), c.gate.as<float>(), q8, q_dim_local,
                                  c.stream->get());
        project_q8(c, lw.wo, q8, dest);
    }

    void decode_ffn(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg,
                    int ff_local, float *dest)
    {
        auto *q8 = q8_blocks(c.q8_buf);
        cudaStream_t stream = c.stream->get();
        const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
        float *ys[2] = {c.ffn_gate.as<float>(), c.ffn_up.as<float>()};
        project_q8_multi(c, q8, ws, ys, 2);
        fused_ops::swiglu_q8_1(c.ffn_gate.as<float>(), c.ffn_up.as<float>(), q8, ff_local, stream);
        project_q8(c, lw.wffn_down, q8, dest);
        (void)cfg;
    }

    void batch_attention_qkv(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg,
                             int pos0, int T, bool sliding, int ring_cap, bool kv_int8,
                             int n_head, int n_kv, bool reuse_packed)
    {
        auto *q8 = q8_blocks(c.batch.q8_buf);
        cudaStream_t stream = c.stream->get();
        if (reuse_packed)
        {
            batch_prepack_if_needed(c, cfg.n_embd, T, true);
            batch_project_act(c, lw.wq, T, c.batch.q.as<float>(), true);
            batch_project_act(c, lw.wk, T, c.batch.k.as<float>(), true);
            batch_project_act(c, lw.wv, T, c.batch.v.as<float>(), true);
            batch_project_act(c, lw.wgate, T, c.batch.gate.as<float>(), true);
        }
        else
        {
            const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
            float *ys[4] = {c.batch.q.as<float>(), c.batch.k.as<float>(),
                            c.batch.v.as<float>(), c.batch.gate.as<float>()};
            project_q8_batch_multi(c, T, q8, ws, ys, 4);
        }

        const float scale = attention_scale(cfg.head_dim);
        if (kv_int8)
        {
            batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                c.batch.q.as<float>(), c.batch.k.as<float>(), c.batch.v.as<float>(),
                lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), pos0, T, n_head,
                n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, sliding, c.device, stream,
                ring_cap);
            batch_ops::gqa_attention_batch_int8_on_device(
                c.batch.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                c.batch.attn_out.as<float>(), pos0, T, n_head, n_kv, cfg.head_dim,
                sliding ? cfg.sliding_window : 0, scale, c.device, stream,
                c.batch.attn_split.as<float>(), ring_cap);
        }
        else
        {
            batch_ops::qk_norm_rope_kv_batch_on_device(
                c.batch.q.as<float>(), c.batch.k.as<float>(), c.batch.v.as<float>(),
                lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(), lw.cache_k.data(),
                lw.cache_v.data(), pos0, T, n_head, n_kv, cfg.head_dim, cfg.rms_eps,
                cfg.rope_base, sliding, c.device, stream, ring_cap);
            batch_ops::gqa_attention_batch_on_device(
                c.batch.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                c.batch.attn_out.as<float>(), pos0, T, n_head, n_kv, cfg.head_dim,
                sliding ? cfg.sliding_window : 0, scale, c.device, stream,
                c.batch.attn_split.as<float>(), ring_cap);
        }
    }

    void batch_attention_out(DeviceContext &c, LayerWeights &lw, int T, int q_dim_local,
                             bool reuse_packed, float *dest)
    {
        auto *q8 = q8_blocks(c.batch.q8_buf);
        batch_fused_ops::attn_gate_q8_1_batch(c.batch.attn_out.as<float>(),
                                              c.batch.gate.as<float>(), q8, T, q_dim_local,
                                              c.stream->get());
        batch_prepack_if_needed(c, q_dim_local, T, reuse_packed);
        batch_project_act(c, lw.wo, T, dest, reuse_packed);
    }

    void batch_ffn(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg, int T,
                   int ff_local, bool reuse_packed, float *dest)
    {
        auto *q8 = q8_blocks(c.batch.q8_buf);
        cudaStream_t stream = c.stream->get();
        batch_prepack_if_needed(c, cfg.n_embd, T, reuse_packed);
        if (reuse_packed)
        {
            batch_project_act(c, lw.wffn_gate, T, c.batch.ffn_gate.as<float>(), true);
            batch_project_act(c, lw.wffn_up, T, c.batch.ffn_up.as<float>(), true);
        }
        else
        {
            const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
            float *ys[2] = {c.batch.ffn_gate.as<float>(), c.batch.ffn_up.as<float>()};
            project_q8_batch_multi(c, T, q8, ws, ys, 2);
        }
        batch_fused_ops::swiglu_q8_1_batch(c.batch.ffn_gate.as<float>(),
                                           c.batch.ffn_up.as<float>(), q8, T, ff_local, stream);
        batch_prepack_if_needed(c, ff_local, T, reuse_packed);
        batch_project_act(c, lw.wffn_down, T, dest, reuse_packed);
    }
} // namespace lajilao::models::glimmer_1_5::forward_ops
