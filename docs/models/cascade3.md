## Cascade-3 30B-A3B

推荐下载：[bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` 单 GGUF（约 24.7GB，混合 Q5_0 / Q8_0 / Q4_K / Q5_K）。架构 `nemotron_h_moe`：52 层 = 23 Mamba2 + 23 relu² MoE（128 专家 top-6 + 共享专家）+ 6 层 NoPE GQA 注意力。

- **速度**（2×RTX 2080 Ti 22G，280W，10,000 token prompt，context 12000，原始 GGUF 权重精度）：prefill **7,008 tok/s**、decode **243 tok/s**；同机 `llama.cpp` 约 4,418 / 140 tok/s，即 **prefill 约 1.6×、decode 约 1.7×**；双卡峰值显存约 12.4GB/卡。
- **支持**：CLI `lajilao-cascade3` / `lajilao --backend cascade3`、server `--backend cascade3`；双卡默认 TP，`--pp` 回退 layer split。
- **适用场景**：适合**一个人用一个 agent**的串行对话；自动复用最长 prompt 前缀 KV cache，命中信息见 `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`。
- **正确性**：固定提示 `The capital of France is` 贪心输出与 llama.cpp 一致（` Paris. The capital of Japan is Tokyo`）；`lajilao_cascade3_test`、`lajilao_cascade3_kernels_test` 通过。

---

[返回 README](../README.md)
