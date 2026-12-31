#pragma once

#include "lajilao/core/gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace lajilao
{
    class Tokenizer;
}

// 优化版 Muse-Glimmer 1.5 推理模型公共接口（sm_75，主仓唯一模型实现）。
// Public interface of the optimized Muse-Glimmer 1.5 model (sm_75); this is the
// only model implementation in src/. The baseline lives under playground/.
namespace lajilao::models::glimmer_1_5
{

    // 模型超参数，从 GGUF 元数据读取。
    // Model hyperparameters loaded from GGUF metadata.
    struct GlimmerConfig
    {
        int n_layers = 52;
        int n_embd = 6656;
        int n_ff = 19968;
        int n_head = 32;
        int n_kv = 2;
        int head_dim = 128;
        int vocab_size = 202048;
        int sliding_window = 2048;
        float rms_eps = 1e-5f;
        float post_norm_eps = 1e-8f;
        float rope_base = 500000.0f;
        float logit_scale = 1.0f;
        float logit_softcap = 20.0f;
        int32_t bos_id = 200000;
        int32_t eos_id = 200001;
        // 1 = 滑窗注意力（RoPE + sliding_window），0 = 全注意力（NoPE）。
        // 1 = sliding attention (RoPE + sliding_window), 0 = full attention (NoPE).
        std::vector<uint8_t> sw_pattern;

        static GlimmerConfig from_index(const gguf::ModelIndex &index);
    };

    // 运行时配置选项。
    // Runtime options.
    struct GlimmerOptions
    {
        std::string model_path;
        int device0 = 0;
        int device1 = 1;
        int num_gpus = 2;
        int split_layer = -1; // 默认 n_layers / 2；default: n_layers / 2
        int max_context = 4096;
        bool use_cuda_graph = false; // 实验性 decode CUDA Graph；experimental decode CUDA Graph replay
        int max_batch = 1024;        // prefill 分块 / 最大 T；prefill chunk / max T
        bool tensor_parallel = true; // 默认双卡张量并行，false 使用按层流水线；true = TP, false = layer PP
        // 运行时 KV cache 使用 INT8 对称量化（默认关闭，保持 FP16）；
        // 也可通过 LAJILAO_KV_INT8=1 开启。
        // Optional runtime INT8 KV cache (default off: FP16). Also enabled by
        // LAJILAO_KV_INT8=1.
        bool kv_int8 = false;
    };

    // DFlash2 投机解码的流式回调：每输出一个 token 调用一次，返回 false 停止生成。
    // Streaming callback for speculative decoding: called once per emitted token;
    // returning false stops generation after that token.
    using DFlash2TokenCallback = std::function<bool(int32_t)>;

    // 批量 prefill 进度回调：done 为已处理的 prompt token 数（含缓存前缀），
    // total 为本次传入的 token 总数。
    // Batch-prefill progress callback: done tokens processed (including cached
    // prefix), total tokens in the supplied prompt slice.
    using PrefillProgressCallback = std::function<void(int done, int total)>;

    // DFlash2 统计信息。
    // DFlash2 speculative decoding statistics.
    struct DFlash2Stats
    {
        int blocks = 0;
        long long drafted = 0;     // 提交给 target 验证的草稿 token 数；draft tokens sent to verification
        long long accepted = 0;    // 被 target 接受的草稿 token 数；draft tokens accepted by target
        long long corrections = 0; // target 生成的纠正/奖励 token 数；target correction/bonus tokens
        long long emitted = 0;
        double prefill_s = 0.0;
        double decode_s = 0.0;
        double draft_s = 0.0;
        double verify_s = 0.0;
        int prefix_reused = 0; // reused prompt tokens from prefix KV cache
    };

    // 优化版 Muse-Glimmer 1.5 30B 模型（sm_75）：DP4A decode、Turing INT8 Tensor Core 批量 prefill、
    // 双卡张量并行（可回退按层流水线）、小 batch split-KV attention、DFlash2 自适应投机解码。
    // Optimized Muse-Glimmer 1.5 30B model (sm_75): DP4A decode, Turing INT8 Tensor Core
    // batched prefill, dual-GPU tensor parallelism with layer-pipeline fallback, small-batch
    // split-KV attention, and adaptive DFlash2 speculative decoding.
    // forward_token() 推进内部序列位置，重新开始前调用 reset_sequence()。
    // forward_token() advances the internal sequence position; call reset_sequence() to start over.
    class GlimmerModel
    {
    public:
        explicit GlimmerModel(const GlimmerOptions &options);
        ~GlimmerModel();
        GlimmerModel(const GlimmerModel &) = delete;
        GlimmerModel &operator=(const GlimmerModel &) = delete;
        GlimmerModel(GlimmerModel &&) noexcept;
        GlimmerModel &operator=(GlimmerModel &&) = delete;

        const GlimmerConfig &config() const;
        const Tokenizer &tokenizer() const;
        int position() const;
        bool kv_int8() const;
        // 所有层 KV cache（K/V 数据 + INT8 scale）的总字节数（跨设备合计）。
        // Total allocated K/V data + scale bytes across all layers/devices.
        size_t kv_cache_bytes() const;

        // 清零序列位置，保留已分配显存和权重。
        // Reset logical sequence position while keeping weights and allocations.
        void reset_sequence();

        // 已缓存 KV 前缀与新 prompt 的最长公共前缀长度；至少保留 1 个 token
        // 重新 prefill，以便得到最新的末行 logits。
        // Longest leading token prefix already resident in KV that matches
        // `tokens`; always leaves at least one token to prefill for fresh logits.
        int reusable_prefix_length(const std::vector<int32_t> &tokens) const;

        // 将逻辑序列位置移动到已缓存的 prefix 长度，后续 prefill/forward
        // 会从该位置继续并覆盖旧 KV。
        // Move the logical sequence position to a cached prefix length; later
        // prefill/forward calls continue from there and overwrite stale KV.
        void set_position(int pos);

        // 在当前序列位置前向计算一个 token，返回贪心 argmax token id。
        // 若 logits_out 非空，写入 softcap 后的词表 logits（vocab_size 个 float）。
        // Run one token at the current position and return the greedy argmax token id.
        // If logits_out is non-null, fill it with softcapped logits (vocab_size floats).
        int32_t forward_token(int32_t token_id, std::vector<float> *logits_out = nullptr);

        // 同 forward_token，但直接在 GPU 上对 softcap 后的 logits 做 temperature/top-p/top-k
        // 采样，只回传 4 字节 token id（避免每步拷贝全词表 logits 和 CPU 排序）。
        // Same as forward_token, but samples temperature/top-p/top-k directly on the GPU
        // from the softcapped logits and copies back only the 4-byte token id. top_k=0
        // disables top-k truncation.
        int32_t forward_token_sampled(int32_t token_id, float temperature, float top_p, int top_k,
                                      uint64_t seed, std::vector<float> *logits_out = nullptr);

        // 流水线批量 prefill：按 max_batch 分块，相邻块重叠执行双卡 PP 阶段。
        // 返回最后一个 prompt 行的贪心 argmax，并将序列位置推进 N。
        // 若 last_logits 非空，写入最后一行的 softcap 后 logits。
        // Pipelined batch prefill: processes N tokens in max_batch chunks with the two PP
        // stages overlapped across adjacent chunks. Returns the greedy argmax of the last
        // prompt row and advances position by N. If last_logits is non-null, fills it with
        // the softcapped last-row logits.
        int32_t prefill_batch(const int32_t *token_ids, int N,
                              std::vector<float> *last_logits = nullptr,
                              const PrefillProgressCallback &on_progress = {});

        // 加载 DFlash2 草稿模型及其 target token_embd/output 表，并启用 tap 采集。
        // drafter_device 默认使用最后一个模型设备（例如 GPU1）。
        // Load the DFlash2 draft GGUF and target token_embd/output tables onto
        // drafter_device (default: last model device, e.g. GPU1), enabling tap capture for
        // the drafter's configured target layers.
        void enable_dflash(const std::string &draft_gguf_path, int drafter_device = -1,
                           const std::string &target_gguf_path = "");
        void disable_dflash();
        bool dflash_enabled() const;
        int dflash_device() const;
        size_t dflash_vram_bytes() const;

        // DFlash2 投机贪心生成（target 验证 / 提交 / 回滚）。
        // 遇到 config().eos_id、stop_tokens 中任意 token 或达到 max_new_tokens 时停止。
        // Speculative greedy generation with target verify/commit/rollback. Stops at
        // config().eos_id, any token in stop_tokens, or max_new_tokens.
        std::vector<int32_t> generate_greedy_dflash2(
            const std::vector<int32_t> &prompt_ids, int max_new_tokens,
            DFlash2Stats *stats = nullptr,
            const std::vector<int32_t> *stop_tokens = nullptr,
            const DFlash2TokenCallback &on_token = {},
            int reuse_prefix = 0,
            const PrefillProgressCallback &on_prefill = {});

        void print_memory_usage(std::ostream &os) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lajilao::models::glimmer_1_5
