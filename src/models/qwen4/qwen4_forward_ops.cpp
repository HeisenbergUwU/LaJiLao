// Qwen4 forward stage launches. Each function is a dependency-explicit slice of
// the model forward; kernel order and fused kernels match the original path.
#include "lajilao/models/qwen4/qwen4_forward_ops.hpp"

namespace lajilao::models::qwen4::forward_ops
{
    using namespace kernels;

    void launch_ple_decode(const LayerWeights &lw, Workspace &w, int pos, bool dyn_pos, int dev,
                           cudaStream_t s)
    {
        const bool ple_q8 = (lw.ple_key_q.q != nullptr || lw.ple_key_q.q4 != nullptr) &&
                            (lw.ple_value_q.q != nullptr || lw.ple_value_q.q4 != nullptr);
        if (ple_q8)
        {
            quantize_split_from_f32(w.ple_emb, w.ple_emb_q, w.ple_emb_d, kPleDim, dev, s);
            gemv_q8_0(lw.ple_key_q, w.ple_emb_q, w.ple_emb_d, w.ple_key, dev, s);
            gemv_q8_0(lw.ple_value_q, w.ple_emb_q, w.ple_emb_d, w.ple_val, dev, s);
        }
        else
        {
            gemv_bf16(lw.ple_key, w.ple_emb, w.ple_key, kPleDim, kHcDim, dev, s);
            gemv_bf16(lw.ple_value, w.ple_emb, w.ple_val, kPleDim, kHidden, dev, s);
        }
        ple_scores(w.ple_key, w.h, lw.ple_norm_key, lw.ple_norm_query, w.ple_s, dev, s);
        if (dyn_pos)
            ple_apply_dyn(w.ple_val, w.h, w.ple_s, lw.ple_norm_conv, lw.ple_conv1d, w.ple_hist,
                          w.meta, dev, s);
        else
            ple_apply(w.ple_val, w.h, w.ple_s, lw.ple_norm_conv, lw.ple_conv1d, w.ple_hist, pos,
                      dev, s);
    }

    void launch_hc_read_decode(const LayerWeights &lw, Workspace &w, bool attn, int dev,
                               cudaStream_t s)
    {
        const Q8Packed &down = attn ? lw.hc_attn_down_ni : lw.hc_ffn_down_ni;
        const Q8Packed &up = attn ? lw.hc_attn_up_p : lw.hc_ffn_up_p;
        gemv_q8_0(down, w.xq_xn_q, w.xq_xn_d, w.lo_raw, dev, s);
        hc_up_finalize(up, w.lo_raw, w.xn, w.x, w.xq_x_q, w.xq_x_d, w.xq_x, kHidden, dev, s);
    }

    void launch_gdn_mixer_decode_pp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int dev, cudaStream_t s)
    {
        gemv_q8_0(lw.gdn_qkv_gate, w.xq_x_q, w.xq_x_d, w.qkvz, dev, s);
        gemv_q8_0(lw.gdn_ba, w.xq_x_q, w.xq_x_d, w.ba, dev, s);
        gdn_conv(w.qkvz, lw.ssm_conv1d, st.gdn_hist->as<float>(), w.conv_out, dev, s);
        gdn_prepare(w.conv_out, w.qn, w.kn, dev, s);
        gdn_step(w.qn, w.kn, w.conv_out, w.qkvz + kGdnConvDim, lw.ssm_a, lw.ssm_dt,
                 lw.ssm_norm, w.ba, w.ba + kGdnVHeads, st.gdn_state->as<float>(), w.tmp_o,
                 w.norm_q, w.norm_d, dev, s);
        gemv_q8_0(lw.gdn_out, w.norm_q, w.norm_d, w.y, dev, s);
    }

    void launch_gdn_mixer_decode_tp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int rank, int dev, cudaStream_t s)
    {
        gemv_q8_0(lw.gdn_qkv_tp, w.xq_x_q, w.xq_x_d, w.qkvz, dev, s);
        gdn_conv_tp(w.qkvz, lw.ssm_conv1d, st.gdn_hist->as<float>(), w.conv_out, w.qn, w.kn,
                    rank, dev, s);
        int8_t *nq = w.norm_q;
        uint16_t *nd = reinterpret_cast<uint16_t *>(w.norm_q + 2048);
        gdn_step_tp(w.qn, w.kn, w.conv_out, w.qkvz + 4096, lw.ssm_a, lw.ssm_dt, lw.ssm_norm,
                    w.ba, w.ba + kGdnVHeads, st.gdn_state->as<float>(), w.tmp_o, nq, nd, rank,
                    dev, s);
        gemv_q8_0(lw.gdn_out, nq, nd, w.red_a, dev, s);
    }

    void launch_qsa_mixer_decode_pp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int pos, int context, int dev, cudaStream_t s)
    {
        gemv_q8_0(lw.qsa_qkv, w.xq_x_q, w.xq_x_d, w.qfullkv, dev, s);
        qsa_q_prep(w.qfullkv, lw.attn_q_norm, pos, w.q_out, w.gate_sig, dev, s);
        qsa_kv_prep(w.qfullkv + kHidden * 4, w.qfullkv + kHidden * 4 + 512, lw.attn_k_norm,
                    st.qsa_k->data(), st.qsa_v->data(), pos, context, dev, s);
        qsa_attention_short(w.q_out, w.gate_sig, st.qsa_k->data(), st.qsa_v->data(), pos,
                            context, w.qsa_act_q, w.qsa_act_d, dev, s);
        gemv_q8_0(lw.qsa_out, w.qsa_act_q, w.qsa_act_d, w.y, dev, s);
    }

    void launch_qsa_mixer_decode_tp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int pos, int context, int dev, cudaStream_t s)
    {
        gemv_q8_0(lw.qsa_qkv, w.xq_x_q, w.xq_x_d, w.qfullkv, dev, s);
        gemm_bf16_pair_decode(lw.indexer_q_proj, lw.indexer_k_proj, w.x, w.idx_q_raw,
                              w.idx_k_raw, kHidden, kIndexerHeads * kIndexerDim, kIndexerDim,
                              dev, s);
        qsa_indexer_q_prep_batch(w.idx_q_raw, lw.indexer_q_norm, pos, w.idx_q, 1, dev, s);
        qsa_indexer_append_batch(w.idx_k_raw, st.idx_tail->as<float>(),
                                 st.idx_dead->as<float>(), st.idx_pooled->as<float>(),
                                 lw.indexer_k_norm, pos, 1, context, dev, s);
        qsa_q_prep_tp_dyn(w.qfullkv, lw.attn_q_norm, w.meta, w.q_out, w.gate_sig, dev, s);
        qsa_kv_prep_tp_dyn(w.qfullkv + 4096, w.qfullkv + 4352, lw.attn_k_norm,
                           st.qsa_k->data(), st.qsa_v->data(), w.meta, context, dev, s);
        int8_t *aq = w.qsa_act_q;
        uint16_t *ad = reinterpret_cast<uint16_t *>(w.qsa_act_q + 2048);
        if (pos + 1 <= 64)
        {
            qsa_attention_tp_dyn(w.q_out, w.gate_sig, st.qsa_k->data(), st.qsa_v->data(),
                                 w.meta, context, aq, ad, dev, s);
        }
        else if (pos + 1 <= kQsaSelectionWidth)
        {
            qsa_attention_sparse_decode(w.q_out, w.gate_sig, st.qsa_k->data(),
                                        st.qsa_v->data(), nullptr, pos + 1, w.decode_attn_part,
                                        aq, ad, dev, s);
        }
        else
        {
            const int max_blocks = context / 4 + 2;
            qsa_indexer_scores_decode(st.idx_pooled->as<float>(),
                                      st.idx_dead->as<float>(), w.idx_q, pos + 1, max_blocks,
                                      w.idx_scores, dev, s);
            qsa_indexer_topk_batch(w.idx_scores, pos, max_blocks, kQsaSelectionWidth, w.idx_ids,
                                   1, dev, s);
            qsa_attention_sparse_decode(w.q_out, w.gate_sig, st.qsa_k->data(),
                                        st.qsa_v->data(), w.idx_ids, kQsaSelectionWidth,
                                        w.decode_attn_part, aq, ad, dev, s);
        }
        gemv_q8_0(lw.qsa_out, aq, ad, w.red_a, dev, s);
    }

    void launch_router_decode(const LayerWeights &lw, Workspace &w, int dev, cudaStream_t s)
    {
        if (lw.router_q8.q != nullptr)
            router_q8_gemv_topk(lw.router_q8, w.xq_x_q, w.xq_x_d, w.logits, w.ids, w.wts, w.sg,
                                w.router_counter, dev, s);
        else
            router_gemv_topk(lw.ffn_gate_inp, w.x, w.logits, kHidden, kExperts + 1, w.ids,
                             w.wts, w.sg, w.router_counter, dev, s);
    }

    void launch_shared_ffn_decode(const LayerWeights &lw, Workspace &w, int dev,
                                  cudaStream_t s)
    {
        gemv_q8_0(lw.shared_gu, w.xq_x_q, w.xq_x_d, w.shared_gu, dev, s);
        gemv_q8_0_shared_down(lw.shared_down, w.shared_gu, w.shared_out, dev, s);
    }

    void launch_moe_experts_decode(const LayerWeights &lw, Workspace &w, int split_rank,
                                   float *out, int include_shared, int dev, cudaStream_t s)
    {
        moe_expert_gate_up(lw.gate_up_quant, lw.ffn_gate_exps, lw.ffn_up_exps, w.xq_x, w.ids,
                           w.act_q8, dev, s, split_rank);
        moe_expert_down(lw.down_quant, lw.ffn_down_exps, w.act_q8, w.ids, w.wts, w.shared_out,
                        w.sg, out, dev, s, split_rank, include_shared);
    }

    void launch_ple_batch(const LayerWeights &lw, BatchWorkspace &b, Workspace &w,
                          int base_pos, int T, int dev, cudaStream_t s)
    {
        const float *ple_in = b.ple_emb_cur != nullptr ? b.ple_emb_cur : b.ple_emb;
        const bool ple_has_bf16 = lw.ple_key != nullptr && lw.ple_value != nullptr;
        const bool ple_q8_ready = lw.ple_key_q.q != nullptr && lw.ple_value_q.q != nullptr;
        const bool ple_q8_tc = lw.ple_key_q.tc != nullptr && lw.ple_value_q.tc != nullptr;
        if (ple_q8_ready && (!ple_has_bf16 || (ple_q8_tc && T >= 64)))
        {
            quantize_f32_q8_0_packed(ple_in, b.xq_x_q, b.xq_x_d, kPleDim, T, dev, s);
            gemv_q8_0_batch(lw.ple_key_q, b.xq_x_q, b.xq_x_d, b.ple_key_buf, T, dev, s);
            gemv_q8_0_batch(lw.ple_value_q, b.xq_x_q, b.xq_x_d, b.ple_val_buf, T, dev, s);
        }
        else
        {
            gemm_bf16_batch(lw.ple_key, ple_in, b.ple_key_buf, kPleDim, kHcDim, T, dev, s);
            gemm_bf16_batch(lw.ple_value, ple_in, b.ple_val_buf, kPleDim, kHidden, T, dev, s);
        }
        ple_scores_batch(b.ple_key_buf, b.h, lw.ple_norm_key, lw.ple_norm_query, b.ple_s_buf, T,
                         dev, s);
        ple_apply_batch(b.ple_val_buf, b.ple_s_buf, lw.ple_norm_conv, lw.ple_conv1d, b.ple_buf,
                        w.ple_hist, b.h, base_pos, T, dev, s);
    }

    void launch_hc_read_attn_batch(const LayerWeights &lw, BatchWorkspace &b, bool after_ple,
                                   int T, int dev, cudaStream_t s)
    {
        const int hc_split = (T >= 1600) ? 2 : 4;
        if (T >= 64 && lw.hc_attn_down_ni.tc != nullptr &&
            (lw.hc_attn_down_ni.K % 256) == 0 && lw.hc_attn_down_ni.N == 260 &&
            ((lw.hc_attn_down_ni.K / 256) % hc_split) == 0)
        {
            gemv_q8_0_batch_splitk_act_quant(
                lw.hc_attn_down_ni, b.xq_xn_q, b.xq_xn_d, b.lo_raw, b.ple_buf, b.hc_act_q,
                b.hc_act_d, 260, kHcRank, hc_split, T, dev, s);
        }
        else
        {
            gemv_q8_0_batch_splitk(lw.hc_attn_down_ni, b.xq_xn_q, b.xq_xn_d, b.lo_raw,
                                   b.ple_buf, hc_split, T, dev, s);
            hc_up_act_quant_batch(b.lo_raw, 260, b.hc_act_q, b.hc_act_d, T, dev, s);
        }
        if (lw.hc_attn_up_p.tc != nullptr && lw.hc_attn_up_p.K == kHcRank &&
            lw.hc_attn_up_p.N == kHcDim)
        {
            const int8_t *qxn = (T >= 64) ? b.xq_xn_q : nullptr;
            const uint16_t *dxn = (T >= 64) ? b.xq_xn_d : nullptr;
            const bool need_x =
                lw.is_full_attention &&
                !(lw.indexer_q_p.tc != nullptr && lw.indexer_k_p.tc != nullptr && T >= 64);
            hc_up_finalize_tc_batch(lw.hc_attn_up_p, b.hc_act_q, b.hc_act_d, b.h, b.hc_inv,
                                    lw.hc_attn_norm, b.xn, after_ple, b.x, b.xq_x_q, b.xq_x_d,
                                    b.xq_x, kHidden, T, dev, s, qxn, dxn, need_x);
        }
        else
        {
            gemv_q8_0_batch(lw.hc_attn_up_p, b.hc_act_q, b.hc_act_d, b.ple_buf, T, dev, s);
            if (after_ple)
                hc_finalize_norm_batch(b.ple_buf, b.h, b.hc_inv, lw.hc_attn_norm, b.x, b.xq_x_q,
                                       b.xq_x_d, b.xq_x, kHidden, T, dev, s);
            else
                hc_finalize_batch(b.ple_buf, b.xn, b.x, b.xq_x_q, b.xq_x_d, b.xq_x, kHidden, T,
                                  dev, s);
        }
    }

    void launch_hc_read_ffn_batch(const LayerWeights &lw, BatchWorkspace &b, int T, int dev,
                                  cudaStream_t s)
    {
        const int hc_split = (T >= 1600) ? 2 : 4;
        if (T >= 64 && lw.hc_ffn_down_ni.tc != nullptr &&
            (lw.hc_ffn_down_ni.K % 256) == 0 && lw.hc_ffn_down_ni.N == 260 &&
            ((lw.hc_ffn_down_ni.K / 256) % hc_split) == 0)
        {
            gemv_q8_0_batch_splitk_act_quant(
                lw.hc_ffn_down_ni, b.xq_xn_q, b.xq_xn_d, b.lo_raw, b.ple_buf, b.hc_act_q,
                b.hc_act_d, 260, kHcRank, hc_split, T, dev, s);
        }
        else
        {
            gemv_q8_0_batch_splitk(lw.hc_ffn_down_ni, b.xq_xn_q, b.xq_xn_d, b.lo_raw,
                                   b.ple_buf, hc_split, T, dev, s);
            hc_up_act_quant_batch(b.lo_raw, 260, b.hc_act_q, b.hc_act_d, T, dev, s);
        }
        if (lw.hc_ffn_up_p.tc != nullptr && lw.hc_ffn_up_p.K == kHcRank &&
            lw.hc_ffn_up_p.N == kHcDim)
        {
            const int8_t *qxn = (T >= 64) ? b.xq_xn_q : nullptr;
            const uint16_t *dxn = (T >= 64) ? b.xq_xn_d : nullptr;
            hc_up_finalize_tc_batch(lw.hc_ffn_up_p, b.hc_act_q, b.hc_act_d, b.h, b.hc_inv,
                                    lw.hc_ffn_norm, b.xn, true, b.x, b.xq_x_q, b.xq_x_d,
                                    b.xq_x, kHidden, T, dev, s, qxn, dxn, false);
        }
        else
        {
            gemv_q8_0_batch(lw.hc_ffn_up_p, b.hc_act_q, b.hc_act_d, b.ple_buf, T, dev, s);
            hc_finalize_norm_batch(b.ple_buf, b.h, b.hc_inv, lw.hc_ffn_norm, b.x, b.xq_x_q,
                                   b.xq_x_d, b.xq_x, kHidden, T, dev, s);
        }
    }

    void launch_gdn_mixer_batch_tp(const LayerWeights &lw, BatchWorkspace &b, LayerState &st,
                                   int rank, int T, int dev, cudaStream_t s)
    {
        gemv_q8_0_batch(lw.gdn_qkv_tp, b.xq_x_q, b.xq_x_d, b.qkvz, T, dev, s);
        gdn_conv_tp_batch(b.qkvz, lw.ssm_conv1d, st.gdn_hist->as<float>(), b.conv_out, b.qn,
                          b.kn, rank, T, dev, s);
        gdn_step_tp_batch(b.qn, b.kn, b.conv_out, b.qkvz, lw.ssm_a, lw.ssm_dt,
                          st.gdn_state->as<float>(), b.tmp_o, rank, T, dev, s);
        gdn_norm_quant_batch(b.tmp_o, b.qkvz, lw.ssm_norm, b.norm_q, b.norm_d, T, dev, s);
        gemv_q8_0_batch(lw.gdn_out, b.norm_q, b.norm_d, b.red_a, T, dev, s);
    }

    void launch_qsa_mixer_batch_tp(const LayerWeights &lw, BatchWorkspace &b, LayerState &st,
                                   int base_pos, int context, int T, int dev, cudaStream_t s)
    {
        gemv_q8_0_batch(lw.qsa_qkv, b.xq_x_q, b.xq_x_d, b.qfullkv, T, dev, s);
        if (lw.indexer_q_p.tc != nullptr && lw.indexer_k_p.tc != nullptr && T >= 64)
        {
            gemv_q8_0_batch(lw.indexer_q_p, b.xq_x_q, b.xq_x_d, b.idx_q_raw, T, dev, s);
            gemv_q8_0_batch(lw.indexer_k_p, b.xq_x_q, b.xq_x_d, b.idx_k_raw, T, dev, s);
        }
        else
        {
            gemm_bf16_batch(lw.indexer_q_proj, b.x, b.idx_q_raw, kHidden,
                            kIndexerHeads * kIndexerDim, T, dev, s);
            gemm_bf16_batch(lw.indexer_k_proj, b.x, b.idx_k_raw, kHidden, kIndexerDim, T, dev,
                            s);
        }
        qsa_indexer_q_prep_batch(b.idx_q_raw, lw.indexer_q_norm, base_pos, b.idx_q, T, dev, s);
        qsa_indexer_append_batch(b.idx_k_raw, st.idx_tail->as<float>(),
                                 st.idx_dead->as<float>(), st.idx_pooled->as<float>(),
                                 lw.indexer_k_norm, base_pos, T, context, dev, s);
        qsa_q_prep_batch(b.qfullkv, lw.attn_q_norm, base_pos, b.q_out, b.gate_sig, T, dev, s);
        qsa_kv_prep_batch(b.qfullkv, lw.attn_k_norm, st.qsa_k->data(), st.qsa_v->data(),
                          base_pos, context, T, dev, s);
        if (base_pos + T <= kQsaSelectionWidth)
            qsa_attention_dense_multihead_batch(b.q_out, b.gate_sig, st.qsa_k->data(),
                                                st.qsa_v->data(), base_pos, context, b.qsa_act_q,
                                                b.qsa_act_d, T, dev, s);
        else
        {
            const int max_blocks = context / 4 + 2;
            qsa_indexer_scores_batch(st.idx_pooled->as<float>(), st.idx_dead->as<float>(),
                                     b.idx_q, base_pos, max_blocks, b.idx_scores, T, dev, s);
            qsa_indexer_topk_batch(b.idx_scores, base_pos, max_blocks, kQsaSelectionWidth,
                                   b.idx_ids, T, dev, s);
            qsa_attention_sparse_batch(b.q_out, b.gate_sig, st.qsa_k->data(),
                                       st.qsa_v->data(), b.idx_ids, base_pos,
                                       kQsaSelectionWidth, T, b.qsa_act_q, b.qsa_act_d,
                                       b.verify_attn_part, dev, s);
        }
        gemv_q8_0_batch(lw.qsa_out, b.qsa_act_q, b.qsa_act_d, b.red_a, T, dev, s);
    }

    void launch_moe_batch_tp(const LayerWeights &lw, BatchWorkspace &b, int rank, int T, int dev,
                             cudaStream_t s)
    {
        gemv_q8_0_batch(lw.router_q8, b.xq_x_q, b.xq_x_d, b.logits, T, dev, s);
        router_topk_batch(b.logits, b.ids, b.wts, b.sg, T, dev, s);
        gemv_q8_0_batch(lw.shared_gu, b.xq_x_q, b.xq_x_d, b.shared_gu, T, dev, s);
        swiglu_quantize_split_batch(b.shared_gu, b.shared_act_q, b.shared_act_d, T, dev, s);
        gemv_q8_0_batch(lw.shared_down, b.shared_act_q, b.shared_act_d, b.shared_out, T, dev, s);
        moe_csr(b.ids, b.expert_offsets, b.expert_src, T, dev, s, b.tile_offsets);
        moe_expert_gate_up_grouped(lw.gate_up_quant, lw.ffn_gate_exps, lw.ffn_up_exps, b.xq_x,
                                   b.expert_offsets, b.expert_src, b.moe_act_q8, dev, s, rank,
                                   b.tile_offsets);
        moe_expert_down_grouped(lw.down_quant, lw.ffn_down_exps, b.moe_act_q8, b.expert_offsets,
                                b.expert_src, b.pair_out, dev, s, rank);
        moe_slot_reduce(b.pair_out, b.wts, b.shared_out, b.sg, b.red_b, kHidden, T,
                        rank == 0 ? 1 : 0, dev, s);
    }
} // namespace lajilao::models::qwen4::forward_ops
